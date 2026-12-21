"""Generic mesh construction and projection onto caller-supplied surfaces."""

from __future__ import annotations

import math
from math import cos, pi, sin
from typing import Any
import bpy
import bmesh
from mathutils import Euler, Matrix, Vector


def _finalize_obj(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    sharp_deg: float = 35.0,
    subsurf: int = 0,
    bevel_w: float = 0.0,
    bevel_segs: int = 2,
    weighted_normal: bool = True,
) -> bpy.types.Object:
    me = obj.data
    if mat is not None:
        me.materials.clear()
        me.materials.append(mat)
    bm = bmesh.new()
    bm.from_mesh(me)
    if bm.faces:
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        try:
            if bm.edges and all(len(e.link_faces) == 2 for e in bm.edges):
                if float(bm.calc_volume(signed=True)) < -1e-6:
                    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        except Exception:
            pass
        bm.normal_update()
        # Real Blender 5.2 hard-surface Smooth-by-Angle via bmesh edge.smooth flags!
        sharp_rad = math.radians(sharp_deg)
        for e in bm.edges:
            if len(e.link_faces) == 2:
                e.smooth = (e.calc_face_angle(0.0) <= sharp_rad)
            else:
                e.smooth = False
        for f in bm.faces:
            f.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.update()
    if bevel_w > 1e-4:
        b = obj.modifiers.new("Bevel", "BEVEL")
        b.width = bevel_w
        b.segments = bevel_segs
        b.limit_method = "ANGLE"
        b.angle_limit = math.radians(32.0)
        b.clamp_overlap = True
        b.harden_normals = False
    if subsurf > 0:
        s = obj.modifiers.new("Subsurf", "SUBSURF")
        s.levels = subsurf
        s.render_levels = subsurf
    if weighted_normal and subsurf == 0:
        wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
        wn.keep_sharp = True
    return obj


def make_mesh(name: str, verts: list, faces: list, mat: bpy.types.Material, sharp_deg: float = 38.0, subsurf: int = 0, bevel_w: float = 0.0) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return _finalize_obj(obj, mat, sharp_deg, subsurf=subsurf, bevel_w=bevel_w)


def loft_rings(name: str, rows: list[list], mat: bpy.types.Material, cap: bool = True, sharp_deg: float = 38.0, subsurf: int = 0, bevel_w: float = 0.0) -> bpy.types.Object:
    k = len(rows[0])
    verts = [tuple(p) for row in rows for p in row]
    faces = []
    for i in range(len(rows) - 1):
        for j in range(k):
            jn = (j + 1) % k
            faces.append((i * k + j, i * k + jn, (i + 1) * k + jn, (i + 1) * k + j))
    if cap and k >= 3:
        faces.append(tuple(reversed(range(k))))
        base = (len(rows) - 1) * k
        faces.append(tuple(range(base, base + k)))
    return make_mesh(name, verts, faces, mat, sharp_deg, subsurf=subsurf, bevel_w=bevel_w)


def revolve_profile(
    name: str,
    pts: list[tuple[float, float]],
    mat: bpy.types.Material,
    origin=(0.0, 0.0, 0.0),
    axis=(0.0, 0.0, 1.0),
    segs: int = 44,
    cap_start: bool = True,
    cap_end: bool = True,
    sharp_deg: float = 38.0,
) -> bpy.types.Object:
    q = Vector(axis).normalized().to_track_quat("Z", "Y")
    o = Vector(origin)
    rows = []
    for z_val, r_val in pts:
        r_safe = max(1e-4, float(r_val))
        rows.append([o + q @ Vector((r_safe * cos(2 * pi * j / segs), r_safe * sin(2 * pi * j / segs), float(z_val))) for j in range(segs)])
    k = segs
    verts = [tuple(p) for row in rows for p in row]
    faces = []
    for i in range(len(rows) - 1):
        for j in range(k):
            jn = (j + 1) % k
            faces.append((i * k + j, i * k + jn, (i + 1) * k + jn, (i + 1) * k + j))
    if cap_start:
        faces.append(tuple(reversed(range(k))))
    if cap_end:
        base = (len(rows) - 1) * k
        faces.append(tuple(range(base, base + k)))
    return make_mesh(name, verts, faces, mat, sharp_deg)


def bevel_box(
    name: str,
    center,
    dims,
    mat: bpy.types.Material,
    bevel: float = 0.02,
    rot_euler=(0.0, 0.0, 0.0),
    segs: int = 3,
) -> bpy.types.Object:
    sx, sy, sz = dims
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    b_w = min(bevel, min(sx, sy, sz) * 0.42)
    if b_w > 1e-4:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b_w, segments=segs, affect="EDGES", clamp_overlap=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(center)
    obj.rotation_euler = Euler(rot_euler, "XYZ")
    return _finalize_obj(obj, mat, 36.0)


def extruded_bevel_poly(
    name: str,
    poly_2d: list[tuple[float, float]],
    thickness: float,
    mat: bpy.types.Material,
    bevel: float = 0.014,
    bevel_segs: int = 3,
    plane: str = "XY",
    offset=(0.0, 0.0, 0.0),
    rot_euler=(0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """Create a clean manifold extruded & beveled 3D solid from a 2D polygon contour!"""
    bm = bmesh.new()
    half_t = 0.5 * thickness
    if plane == "XY":
        v_bot = [bm.verts.new((x, y, -half_t)) for x, y in poly_2d]
        v_top = [bm.verts.new((x, y, half_t)) for x, y in poly_2d]
    elif plane == "XZ":
        v_bot = [bm.verts.new((x, -half_t, z)) for x, z in poly_2d]
        v_top = [bm.verts.new((x, half_t, z)) for x, z in poly_2d]
    else:  # YZ
        v_bot = [bm.verts.new((-half_t, y, z)) for y, z in poly_2d]
        v_top = [bm.verts.new((half_t, y, z)) for y, z in poly_2d]
    bm.faces.new(list(reversed(v_bot)))
    bm.faces.new(v_top)
    n = len(poly_2d)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([v_bot[i], v_bot[j], v_top[j], v_top[i]])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if bevel > 1e-4:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=bevel_segs, affect="EDGES", clamp_overlap=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(offset)
    obj.rotation_euler = Euler(rot_euler, "XYZ")
    return _finalize_obj(obj, mat, 38.0)


def cylinder_rod(name: str, p0, p1, radius: float, mat: bpy.types.Material, segs: int = 24, chamfer: float = 0.06) -> bpy.types.Object:
    v0 = Vector(p0)
    v1 = Vector(p1)
    d = v1 - v0
    L = d.length
    if L < 1e-5:
        L = 1e-3
        d = Vector((0, 0, 1))
    c = min(chamfer * L, radius * 0.35)
    pts = [(0.0, radius * 0.86), (c, radius), (L - c, radius), (L, radius * 0.86)]
    return revolve_profile(name, pts, mat, origin=v0, axis=d, segs=segs)


def curved_pipe(name: str, pts: list, radius: float, mat: bpy.types.Material, res_u: int = 12, bev_res: int = 5) -> bpy.types.Object:
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = res_u
    cu.bevel_depth = radius
    cu.bevel_resolution = bev_res
    cu.use_fill_caps = True
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    for bp, pt in zip(sp.bezier_points, pts):
        bp.co = Vector(pt)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    obj = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.active_object
    obj.select_set(False)
    return _finalize_obj(obj, mat, 42.0)


def uv_sphere(name: str, center, scale_xyz, mat: bpy.types.Material, segs: int = 24, rings: int = 14) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
    bmesh.ops.scale(bm, vec=scale_xyz, verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(center)
    return _finalize_obj(obj, mat, 45.0)


def _build_host_bvh(host_objs) -> Any:
    """Build a combined world-space BVHTree from one or more evaluated Blender mesh objects."""
    from mathutils.bvhtree import BVHTree

    if not isinstance(host_objs, (list, tuple)):
        host_objs = [host_objs]
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    verts_all: list[Vector] = []
    polys_all: list[tuple[int, int, int]] = []
    for o in host_objs:
        if o is None or o.type != "MESH":
            continue
        oe = o.evaluated_get(depsgraph)
        me = oe.to_mesh()
        try:
            if not me or len(me.vertices) < 3:
                continue
            me.calc_loop_triangles()
            if not me.loop_triangles:
                continue
            base_idx = len(verts_all)
            mw = oe.matrix_world
            verts_all.extend(mw @ v.co for v in me.vertices)
            for lt in me.loop_triangles:
                vs = lt.vertices
                polys_all.append((base_idx + vs[0], base_idx + vs[1], base_idx + vs[2]))
        finally:
            oe.to_mesh_clear()
    if not verts_all or not polys_all:
        return None
    return BVHTree.FromPolygons(verts_all, polys_all, all_triangles=True)


def _sample_host_surface_x(bvh, y: float, z: float, side_sign: float, fallback_x: float = 0.5, max_ray_x: float = 25.0) -> tuple[Vector, Vector]:
    """Raycast horizontally inward from outside `(side_sign * max_ray_x, y, z)` onto host BVH; fallback to nearest."""
    if bvh is not None:
        r_start = max(abs(fallback_x) * 4.0, float(max_ray_x))
        orig = Vector((side_sign * r_start, y, z))
        direc = Vector((-side_sign, 0.0, 0.0))
        loc, nrm, _idx, _dist = bvh.ray_cast(orig, direc, r_start * 2.0)
        if loc is not None and nrm is not None:
            if nrm.dot(Vector((side_sign, 0.0, 0.0))) < 0.0:
                nrm = -nrm
            return loc, nrm.normalized()
        loc2, nrm2, _idx2, _dist2 = bvh.find_nearest(Vector((side_sign * abs(fallback_x), y, z)))
        if loc2 is not None and nrm2 is not None:
            if nrm2.dot(Vector((side_sign, 0.0, 0.0))) < 0.0:
                nrm2 = -nrm2
            return loc2, nrm2.normalized()
    raise ValueError("Cannot project strip onto empty host surface")


def surface_conform_panel(
    name: str,
    host_objs,
    y_start: float,
    y_end: float,
    z_bot_func,
    z_top_func,
    side_sign: float,
    mat: bpy.types.Material,
    *,
    thickness: float = 0.012,
    recess_into_host: float = 0.008,
    end_taper_frac: float = 0.0,
    front_taper_frac: float | None = None,
    n_y: int = 28,
    n_z: int = 8,
    y_lead_slant_m: float = 0.0,
    max_proud_mm: float = 22.0,
    sharp_deg: float = 28.0,
) -> bpy.types.Object:
    """Project a caller-defined strip onto an explicit host along the X axis."""
    bvh = _build_host_bvh(host_objs)
    host_list = host_objs if isinstance(host_objs, (list, tuple)) else [host_objs]
    host_primary = ",".join(o.name for o in host_list if o is not None)

    rows: list[list[tuple[float, float, float]]] = []
    for i in range(n_y):
        t = i / max(1, n_y - 1)
        y_base = y_start + (y_end - y_start) * t
        zb = float(z_bot_func(t))
        zt = float(z_top_func(t))
        if zt <= zb:
            raise ValueError("Panel top must exceed its bottom")
        # Smooth cosine taper near Y ends (front_taper_frac defaults to end_taper_frac; set 0.0 for crisp vertical front border!)
        f_taper = end_taper_frac if front_taper_frac is None else float(front_taper_frac)
        fade = 1.0
        if f_taper > 1e-4 and t < f_taper:
            fade = 0.15 + 0.85 * math.sin(0.5 * math.pi * (t / f_taper))
        elif end_taper_frac > 1e-4 and t > 1.0 - end_taper_frac:
            fade = 0.15 + 0.85 * math.sin(0.5 * math.pi * ((1.0 - t) / end_taper_frac))
        th_i = thickness * fade
        outer_pts: list[tuple[float, float, float]] = []
        inner_pts: list[tuple[float, float, float]] = []
        for j in range(n_z):
            v = j / max(1, n_z - 1)  # 0 = bottom -> 1 = top
            z_cur = zb + (zt - zb) * v
            y_cur = y_base + y_lead_slant_m * (1.0 - v) * max(0.0, 1.0 - t * 5.0)
            loc, nrm = _sample_host_surface_x(bvh, y_cur, z_cur, side_sign)
            p_out = loc + nrm * th_i
            p_in = loc - nrm * recess_into_host
            outer_pts.append((float(p_out.x), float(p_out.y), float(p_out.z)))
            inner_pts.append((float(p_in.x), float(p_in.y), float(p_in.z)))
        ring = outer_pts + list(reversed(inner_pts))
        if side_sign < 0:
            ring = list(reversed(ring))
        rows.append(ring)

    obj = loft_rings(name, rows, mat, cap=True, sharp_deg=sharp_deg)
    obj["as_interface_type"] = "surface_panel"
    obj["as_host_name"] = host_primary
    obj["as_max_proud_mm"] = float(max_proud_mm)
    return obj
