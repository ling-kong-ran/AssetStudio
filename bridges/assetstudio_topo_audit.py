"""Topology Diagnostics, Loop-Group Colorization & 6-View Quad-Wireframe Audit (`bridges/assetstudio_topo_audit.py`).

Provides quantitative topology observability and visual inspection for Blender meshes:
  1. `diagnose_mesh_topology`:
     - Quad ratio, manifold/watertight check, zero-area face check
     - Tangent-plane edge-loop turning angle jitter (`mean`, `p95`, `max`, worst coords)
     - Checkerboard quad area CV, aspect ratio P95, 90-degree angle deviation P95
     - Pole classification (`v3`, `v5`, `v6plus`) & high-stress / joint-zone pole alerts
     - Automatic face-loop / closed-ring decomposition
     - Overall `topologyScore` (0..100) + actionable `defects` list
  2. `render_topo_6view_audit`:
     - Non-destructively duplicates scene meshes with per-quad UV (`[0,0],[1,0],[1,1],[0,1]`)
       for razor-sharp TRUE quad wireframe rendering (no fake triangle diagonals!)
     - Colors coherent face-loop bands & closed rings with distinct high-contrast colors
       (triangles/N-gons highlighted in crimson; optional bad-pole markers)
     - Renders 6 views (`front`, `back`, `right`, `left`, `front_34`, `back_34`) + a 2x3
       stitched contact sheet (`topo_6view_sheet.png`) using pure Blender (zero PIL dep).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

from assetstudio_quad_kit import find_poles, trace_face_loop
from assetstudio_topo_optimizer import _opposite_edge_pairs, _tangent_turning_angle_deg

# Distinct pastel-to-vivid sRGB palette for topological face-loop bands (readability-first)
LOOP_BAND_PALETTE: list[tuple[float, float, float]] = [
    (0.78, 0.80, 0.84),  # neutral base light grey
    (0.24, 0.68, 0.64),  # teal
    (0.86, 0.56, 0.24),  # amber orange
    (0.56, 0.44, 0.78),  # violet
    (0.32, 0.56, 0.84),  # steel blue
    (0.82, 0.36, 0.56),  # rose pink
    (0.42, 0.72, 0.40),  # sage green
    (0.84, 0.74, 0.30),  # ochre gold
    (0.28, 0.74, 0.82),  # cyan
    (0.76, 0.46, 0.38),  # terracotta
    (0.64, 0.68, 0.34),  # olive
    (0.68, 0.48, 0.72),  # orchid
]
NON_QUAD_ALERT_COLOR = (0.92, 0.12, 0.14)


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def decompose_face_loops(bm: bmesh.types.BMesh) -> dict[str, Any]:
    """Partition quad faces into coherent topological face-loop bands (prioritizing closed rings).

    Returns:
      faceGroupMap: dict[face_index, group_id] (-1 for non-quads)
      groups: list[{id, isClosed, faceCount}]
    """
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Discover candidate maximal face-loops across edges
    seen_loop_sigs: set[tuple[int, ...]] = set()
    candidates: list[tuple[bool, int, list[int]]] = []

    visited_edge_dir: set[int] = set()
    for e in bm.edges:
        if e.index in visited_edge_dir:
            continue
        quad_adj = [f for f in e.link_faces if len(f.verts) == 4]
        if not quad_adj:
            continue
        tr = trace_face_loop(bm, e.index)
        fids = tr["faceIndices"]
        for re_idx in tr["ringEdgeIndices"]:
            visited_edge_dir.add(re_idx)
        if not fids:
            continue
        sig = tuple(sorted(fids))
        if sig in seen_loop_sigs:
            continue
        seen_loop_sigs.add(sig)
        candidates.append((bool(tr["isClosed"]), len(fids), fids))

    # Prefer closed rings first (compact rings highlight limb/joint/collar topology cleanly), then longer strips
    candidates.sort(key=lambda item: (not item[0], -item[1]))

    assigned: dict[int, int] = {}
    groups: list[dict[str, Any]] = []
    gid = 0
    for is_closed, _, fids in candidates:
        unassigned = [fi for fi in fids if fi not in assigned]
        if not unassigned:
            continue
        # Only register as a distinct loop band if at least 40% of its faces are still unassigned
        if len(unassigned) >= max(2, int(0.4 * len(fids))):
            for fi in unassigned:
                assigned[fi] = gid
            groups.append({"id": gid, "isClosed": is_closed, "faceCount": len(unassigned)})
            gid += 1

    # Assign remaining quads to group 0 (base neutral) or new fallback group, non-quads to -1
    for f in bm.faces:
        if len(f.verts) != 4:
            assigned[f.index] = -1
        elif f.index not in assigned:
            assigned[f.index] = 0

    closed_count = sum(1 for g in groups if g["isClosed"])
    return {
        "faceGroupMap": assigned,
        "groups": groups,
        "loopGroupCount": len(groups),
        "closedRingCount": closed_count,
    }


def diagnose_mesh_topology(
    obj: bpy.types.Object,
    *,
    joint_zones: Sequence[dict[str, Any]] | None = None,
    high_curvature_deg: float = 28.0,
) -> dict[str, Any]:
    """Compute quantitative topology diagnostics and actionable defects for one mesh object."""
    if obj.type != "MESH" or not obj.data.polygons:
        return {"ok": False, "objectName": obj.name, "reason": "Object is not a non-empty mesh"}

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    mat_w = obj.matrix_world.copy()

    try:
        total_faces = len(bm.faces)
        quad_count = 0
        tri_count = 0
        ngon_count = 0
        zero_area = 0
        non_quad_coords: list[list[float]] = []

        areas: list[float] = []
        aspects: list[float] = []
        angle_devs: list[float] = []
        worst_quads: list[tuple[float, list[float], int]] = []

        for f in bm.faces:
            n_v = len(f.verts)
            area = float(f.calc_area())
            if area < 1e-10:
                zero_area += 1
            if n_v == 4:
                quad_count += 1
                areas.append(area)
                vs = [v.co for v in f.verts]
                lens = [(vs[(i + 1) % 4] - vs[i]).length for i in range(4)]
                asp = max(lens) / max(min(lens), 1e-8)
                aspects.append(asp)
                max_dev = 0.0
                for i in range(4):
                    a = vs[(i - 1) % 4] - vs[i]
                    b = vs[(i + 1) % 4] - vs[i]
                    la, lb = a.length, b.length
                    if la > 1e-8 and lb > 1e-8:
                        ang = math.degrees(math.acos(max(-1.0, min(1.0, a.dot(b) / (la * lb)))))
                        dev = abs(ang - 90.0)
                        angle_devs.append(dev)
                        if dev > max_dev:
                            max_dev = dev
                if max_dev > 25.0 or asp > 3.5:
                    wc = mat_w @ f.calc_center_median()
                    worst_quads.append((max_dev + asp * 5.0, [round(wc.x, 4), round(wc.y, 4), round(wc.z, 4)], f.index))
            elif n_v == 3:
                tri_count += 1
                if len(non_quad_coords) < 10:
                    wc = mat_w @ f.calc_center_median()
                    non_quad_coords.append([round(wc.x, 4), round(wc.y, 4), round(wc.z, 4)])
            else:
                ngon_count += 1
                if len(non_quad_coords) < 10:
                    wc = mat_w @ f.calc_center_median()
                    non_quad_coords.append([round(wc.x, 4), round(wc.y, 4), round(wc.z, 4)])

        non_manifold = sum(1 for e in bm.edges if len(e.link_faces) > 2 or len(e.link_faces) == 0)
        boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)

        # Tangent-plane edge-loop turning jitter
        turn_angles: list[float] = []
        worst_jitter: list[tuple[float, list[float], int]] = []
        for v in bm.verts:
            pairs = _opposite_edge_pairs(v)
            if not pairs:
                continue
            n = v.normal.normalized() if v.normal.length > 1e-8 else Vector((0.0, 0.0, 1.0))
            v_max = 0.0
            for va, vb in pairs:
                deg = _tangent_turning_angle_deg(va.co, v.co, vb.co, n)
                turn_angles.append(deg)
                if deg > v_max:
                    v_max = deg
            if v_max > 15.0:
                wc = mat_w @ v.co
                worst_jitter.append((v_max, [round(wc.x, 4), round(wc.y, 4), round(wc.z, 4)], v.index))

        worst_jitter.sort(key=lambda x: -x[0])
        worst_quads.sort(key=lambda x: -x[0])

        # Poles + optional joint-zone stress flagging
        poles = find_poles(obj, high_curvature_deg=high_curvature_deg)
        v3_cnt = sum(1 for p in poles if p["valence"] == 3)
        v5_cnt = sum(1 for p in poles if p["valence"] == 5)
        v6_cnt = sum(1 for p in poles if p["valence"] >= 6)
        joint_poles: list[dict[str, Any]] = []
        if joint_zones:
            for p in poles:
                p_vec = Vector(p["worldPos"])
                for jz in joint_zones:
                    jc = Vector(jz["center"])
                    jr = float(jz.get("radius", 0.1))
                    if (p_vec - jc).length <= jr:
                        p["jointZone"] = str(jz.get("name", "joint"))
                        p["highStress"] = True
                        joint_poles.append(p)
                        break

        high_stress_poles = [p for p in poles if p["highStress"]]

        # Loop decomposition
        loop_info = decompose_face_loops(bm)

        # Summary statistics
        quad_ratio = float(quad_count) / float(max(1, total_faces))
        area_cv = 0.0
        if len(areas) >= 2:
            arr = np.asarray(areas, dtype=np.float64)
            mu = float(arr.mean())
            if mu > 1e-12:
                area_cv = float(arr.std() / mu)

        jitter_mean = float(np.mean(turn_angles)) if turn_angles else 0.0
        jitter_p95 = float(np.percentile(turn_angles, 95)) if turn_angles else 0.0
        jitter_max = float(max(turn_angles)) if turn_angles else 0.0
        aspect_p95 = float(np.percentile(aspects, 95)) if aspects else 1.0
        ang_mean = float(np.mean(angle_devs)) if angle_devs else 0.0
        ang_p95 = float(np.percentile(angle_devs, 95)) if angle_devs else 0.0

        # Compute 0..100 topology score + structured defects
        score = 100.0
        defects: list[dict[str, Any]] = []
        if non_manifold > 0:
            score -= min(35.0, non_manifold * 4.0)
            defects.append(
                {
                    "severity": "P0",
                    "kind": "non_manifold_edges",
                    "count": non_manifold,
                    "suggestedFix": "Clean non-manifold edges or run QuadTransaction-guarded rebuild",
                }
            )
        if quad_ratio < 0.99:
            score -= min(30.0, (1.0 - quad_ratio) * 60.0)
            defects.append(
                {
                    "severity": "P1" if quad_ratio < 0.90 else "P2",
                    "kind": "non_quad_faces",
                    "triCount": tri_count,
                    "ngonCount": ngon_count,
                    "sampleCoords": non_quad_coords[:5],
                    "suggestedFix": "Replace triangles/N-gons using assetstudio_quad_kit 3->1 / 2->1 / 4->2 transitions",
                }
            )
        if jitter_p95 > 12.0:
            score -= min(18.0, (jitter_p95 - 12.0) * 0.65)
            defects.append(
                {
                    "severity": "P1" if jitter_p95 > 25.0 else "P2",
                    "kind": "edge_loop_jitter",
                    "p95Deg": round(jitter_p95, 2),
                    "worstCoords": [w[1] for w in worst_jitter[:5]],
                    "suggestedFix": "Run optimize_quad_topology / fair_quad_edge_loops to smooth tangent-plane edge flow",
                }
            )
        if ang_p95 > 20.0 or area_cv > 0.45:
            score -= min(15.0, max(0.0, (ang_p95 - 20.0) * 0.35) + max(0.0, (area_cv - 0.45) * 12.0))
            defects.append(
                {
                    "severity": "P2",
                    "kind": "quad_skew_or_uneven_density",
                    "angleDevP95Deg": round(ang_p95, 2),
                    "areaCV": round(area_cv, 3),
                    "worstCoords": [w[1] for w in worst_quads[:5]],
                    "suggestedFix": "Run equalize_quad_grid for checkerboard density and 90-degree orthogonality",
                }
            )
        if high_stress_poles:
            score -= min(15.0, len(high_stress_poles) * 1.5)
            defects.append(
                {
                    "severity": "P1" if (v6_cnt > 0 or joint_poles) else "P2",
                    "kind": "high_stress_poles",
                    "count": len(high_stress_poles),
                    "v6PlusCount": v6_cnt,
                    "jointZonePoles": len(joint_poles),
                    "samplePoles": high_stress_poles[:6],
                    "suggestedFix": "Use assetstudio_quad_kit.shift_pole or insert_concentric_loop_patch to move poles out of creases/joints",
                }
            )

        score = round(max(0.0, min(100.0, score)), 2)
        return {
            "ok": True,
            "objectName": obj.name,
            "topologyScore": score,
            "totalFaces": total_faces,
            "quadCount": quad_count,
            "triCount": tri_count,
            "ngonCount": ngon_count,
            "quadRatio": round(quad_ratio, 4),
            "nonManifoldEdges": non_manifold,
            "boundaryEdges": boundary_edges,
            "zeroAreaFaces": zero_area,
            "isWatertight": (non_manifold == 0 and boundary_edges == 0),
            "edgeTurnJitterDeg": {
                "mean": round(jitter_mean, 3),
                "p95": round(jitter_p95, 3),
                "max": round(jitter_max, 3),
                "worstVerts": [{"angleDeg": round(w[0], 2), "worldPos": w[1], "vertIndex": w[2]} for w in worst_jitter[:5]],
            },
            "quadUniformity": {
                "areaCV": round(area_cv, 4),
                "aspectRatioP95": round(aspect_p95, 3),
                "angleDeviationMeanDeg": round(ang_mean, 3),
                "angleDeviationP95Deg": round(ang_p95, 3),
            },
            "poles": {
                "total": len(poles),
                "v3": v3_cnt,
                "v5": v5_cnt,
                "v6Plus": v6_cnt,
                "highStressCount": len(high_stress_poles),
                "jointZoneCount": len(joint_poles),
                "highStressSamples": high_stress_poles[:8],
            },
            "loops": {
                "loopGroupCount": loop_info["loopGroupCount"],
                "closedRingCount": loop_info["closedRingCount"],
            },
            "defects": defects,
            "_faceGroupMap": loop_info["faceGroupMap"],
            "_highStressPoles": high_stress_poles,
        }
    finally:
        bm.free()


def _create_quad_wire_loop_material(name: str, wire_width: float = 0.042) -> bpy.types.Material:
    """Create a Cycles material showing true quad wireframes over per-loop colors (no triangle diagonals)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.78
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25

    col_attr = nodes.new("ShaderNodeAttribute")
    col_attr.attribute_name = "__TopoLoopCol"

    uv_node = nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "__TopoQuadUV"

    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(uv_node.outputs["UV"], sep.inputs["Vector"])

    # du = min(u, 1 - u), dv = min(v, 1 - v), edge_d = min(du, dv)
    one_minus_u = nodes.new("ShaderNodeMath")
    one_minus_u.operation = "SUBTRACT"
    one_minus_u.inputs[0].default_value = 1.0
    links.new(sep.outputs["X"], one_minus_u.inputs[1])

    du = nodes.new("ShaderNodeMath")
    du.operation = "MINIMUM"
    links.new(sep.outputs["X"], du.inputs[0])
    links.new(one_minus_u.outputs["Value"], du.inputs[1])

    one_minus_v = nodes.new("ShaderNodeMath")
    one_minus_v.operation = "SUBTRACT"
    one_minus_v.inputs[0].default_value = 1.0
    links.new(sep.outputs["Y"], one_minus_v.inputs[1])

    dv = nodes.new("ShaderNodeMath")
    dv.operation = "MINIMUM"
    links.new(sep.outputs["Y"], dv.inputs[0])
    links.new(one_minus_v.outputs["Value"], dv.inputs[1])

    edge_d = nodes.new("ShaderNodeMath")
    edge_d.operation = "MINIMUM"
    links.new(du.outputs["Value"], edge_d.inputs[0])
    links.new(dv.outputs["Value"], edge_d.inputs[1])

    is_wire = nodes.new("ShaderNodeMath")
    is_wire.operation = "LESS_THAN"
    links.new(edge_d.outputs["Value"], is_wire.inputs[0])
    is_wire.inputs[1].default_value = float(wire_width)

    mix_col = nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    links.new(is_wire.outputs["Value"], mix_col.inputs["Factor"])
    links.new(col_attr.outputs["Color"], mix_col.inputs[6])  # A = loop color
    mix_col.inputs[7].default_value = (0.012, 0.013, 0.016, 1.0)  # B = crisp dark wire

    links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _apply_loop_color_and_quad_uv(
    dup_obj: bpy.types.Object,
    face_group_map: dict[int, int],
    mat: bpy.types.Material,
) -> None:
    """Assign per-quad `[0,0],[1,0],[1,1],[0,1]` UV and per-loop color attribute on a duplicate mesh."""
    me = dup_obj.data
    me.materials.clear()
    me.materials.append(mat)

    uv_layer = me.uv_layers.new(name="__TopoQuadUV")
    col_attr = me.color_attributes.new(name="__TopoLoopCol", type="FLOAT_COLOR", domain="CORNER")

    quad_uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    tri_uvs = ((0.0, 0.0), (1.0, 0.0), (0.5, 1.0))

    n_pal = len(LOOP_BAND_PALETTE)
    for poly in me.polygons:
        gid = face_group_map.get(poly.index, 0)
        if gid < 0 or poly.loop_total != 4:
            rgb = NON_QUAD_ALERT_COLOR
        else:
            rgb = LOOP_BAND_PALETTE[gid % n_pal]
        lin = (_srgb_to_linear(rgb[0]), _srgb_to_linear(rgb[1]), _srgb_to_linear(rgb[2]), 1.0)

        for local_i, loop_idx in enumerate(poly.loop_indices):
            if poly.loop_total == 4:
                uv_layer.data[loop_idx].uv = quad_uvs[local_i]
            elif poly.loop_total == 3:
                uv_layer.data[loop_idx].uv = tri_uvs[local_i]
            else:
                ang = 2.0 * math.pi * local_i / max(1, poly.loop_total)
                uv_layer.data[loop_idx].uv = (0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang))
            col_attr.data[loop_idx].color = lin


def _stitch_2x3_sheet_blender(view_paths: list[str], out_sheet: Path) -> str | None:
    """Stitch up to 6 equal-size PNGs into a 3-column x 2-row contact sheet using pure Blender images."""
    valid = [p for p in view_paths if Path(p).is_file()]
    if not valid:
        return None
    loaded = []
    try:
        for p in valid[:6]:
            im = bpy.data.images.load(p, check_existing=False)
            w, h = int(im.size[0]), int(im.size[1])
            buf = np.empty(w * h * 4, dtype=np.float32)
            im.pixels.foreach_get(buf)
            loaded.append((w, h, buf.reshape((h, w, 4))))
            bpy.data.images.remove(im)
        tw, th = loaded[0][0], loaded[0][1]
        cols, rows = 3, 2
        sheet = np.full((th * rows, tw * cols, 4), (0.12, 0.13, 0.15, 1.0), dtype=np.float32)
        for idx, (w, h, arr) in enumerate(loaded):
            if w != tw or h != th:
                continue
            r = idx // cols  # 0 = top row, 1 = bottom row
            c = idx % cols
            # Blender pixel buffer has y=0 at bottom -> row 0 goes to upper half
            y0 = (rows - 1 - r) * th
            x0 = c * tw
            sheet[y0 : y0 + th, x0 : x0 + tw, :] = arr

        out_im = bpy.data.images.new("__TopoSheet", width=tw * cols, height=th * rows, alpha=True)
        out_im.pixels.foreach_set(sheet.ravel())
        out_im.filepath_raw = str(out_sheet)
        out_im.file_format = "PNG"
        out_im.save()
        bpy.data.images.remove(out_im)
        return str(out_sheet)
    except Exception:
        return None


def render_topo_6view_audit(
    objects: Sequence[bpy.types.Object],
    out_dir: str | Path,
    *,
    joint_zones: Sequence[dict[str, Any]] | None = None,
    width: int = 640,
    height: int = 640,
    samples: int = 8,
    wire_width: float = 0.042,
    mark_bad_poles: bool = True,
) -> dict[str, Any]:
    """Run full topology diagnostics AND render 6-view loop-colorized quad-wireframe PNGs + sheet."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    mesh_objs = [o for o in objects if o.type == "MESH" and not o.name.startswith("__") and len(o.data.polygons) > 0]
    if not mesh_objs:
        return {"ok": False, "reason": "No mesh objects to audit"}

    # 1. Diagnose every target mesh
    per_object: list[dict[str, Any]] = []
    face_maps: dict[str, dict[int, int]] = {}
    all_bad_poles: list[Vector] = []
    for o in mesh_objs:
        diag = diagnose_mesh_topology(o, joint_zones=joint_zones)
        face_maps[o.name] = diag.pop("_faceGroupMap", {})
        for hp in diag.pop("_highStressPoles", []):
            all_bad_poles.append(Vector(hp["worldPos"]))
        per_object.append(diag)

    # Compute overall bounds
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in mesh_objs:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
    center = 0.5 * (mn + mx)
    size = mx - mn
    span = max(size.x, size.y, size.z, 1e-3)

    # 2. Build non-destructive temporary duplicates + studio rig
    scene = bpy.context.scene
    orig_hide_render = {o: o.hide_render for o in scene.objects}
    orig_engine = scene.render.engine
    orig_res_x, orig_res_y = scene.render.resolution_x, scene.render.resolution_y
    orig_samples = getattr(scene.cycles, "samples", 16)
    orig_cam = scene.camera
    orig_world = scene.world

    temp_objs: list[bpy.types.Object] = []
    temp_meshes: list[bpy.types.Mesh] = []
    temp_mats: list[bpy.types.Material] = []
    temp_lights: list[bpy.types.Light] = []
    temp_cams: list[bpy.types.Camera] = []
    temp_world = None

    views_out: dict[str, str] = {}
    sheet_path: str | None = None

    try:
        for o in scene.objects:
            o.hide_render = True

        wire_mat = _create_quad_wire_loop_material("__TopoAuditWireMat", wire_width=wire_width)
        temp_mats.append(wire_mat)

        for o in mesh_objs:
            dup_me = o.data.copy()
            dup_o = bpy.data.objects.new(f"__TopoDup_{o.name}", dup_me)
            dup_o.matrix_world = o.matrix_world.copy()
            scene.collection.objects.link(dup_o)
            _apply_loop_color_and_quad_uv(dup_o, face_maps.get(o.name, {}), wire_mat)
            temp_objs.append(dup_o)
            temp_meshes.append(dup_me)

        # Optional small red markers on high-stress poles
        if mark_bad_poles and all_bad_poles:
            pole_mat = bpy.data.materials.new("__TopoPoleMat")
            pole_mat.use_nodes = True
            bsdf = pole_mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.95, 0.08, 0.08, 1.0)
                if "Emission Color" in bsdf.inputs:
                    bsdf.inputs["Emission Color"].default_value = (1.0, 0.12, 0.08, 1.0)
                    bsdf.inputs["Emission Strength"].default_value = 1.5
            temp_mats.append(pole_mat)
            r_mark = span * 0.011
            for pi, p_pos in enumerate(all_bad_poles[:32]):
                bm_p = bmesh.new()
                bmesh.ops.create_icosphere(bm_p, subdivisions=1, radius=r_mark)
                m_p = bpy.data.meshes.new(f"__TopoPole_{pi}")
                bm_p.to_mesh(m_p)
                bm_p.free()
                m_p.materials.append(pole_mat)
                o_p = bpy.data.objects.new(f"__TopoPole_{pi}", m_p)
                o_p.location = p_pos
                scene.collection.objects.link(o_p)
                temp_objs.append(o_p)
                temp_meshes.append(m_p)

        # Studio neutral world & soft 3-point lighting for clear shading
        temp_world = bpy.data.worlds.new("__TopoAuditWorld")
        temp_world.use_nodes = True
        bg = temp_world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.14, 0.15, 0.17, 1.0)
            bg.inputs[1].default_value = 0.85
        scene.world = temp_world

        for li, (offset, energy) in enumerate(
            (
                ((span * 1.8, -span * 2.2, span * 2.0), 4.0 * span * span),
                ((-span * 2.0, span * 1.6, span * 1.4), 2.5 * span * span),
            )
        ):
            ld = bpy.data.lights.new(f"__TopoLight_{li}", type="AREA")
            ld.energy = energy
            ld.size = span * 1.5
            lo = bpy.data.objects.new(f"__TopoLight_{li}", ld)
            lo.location = center + Vector(offset)
            direction = (center - lo.location).normalized()
            lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            scene.collection.objects.link(lo)
            temp_objs.append(lo)
            temp_lights.append(ld)

        cam_data = bpy.data.cameras.new("__TopoCam")
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = span * 1.18
        cam_data.clip_start = 0.001
        cam_data.clip_end = span * 20.0
        cam_obj = bpy.data.objects.new("__TopoCam", cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj
        temp_objs.append(cam_obj)
        temp_cams.append(cam_data)

        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = max(4, int(samples))
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 2
        scene.cycles.diffuse_bounces = 1
        scene.render.resolution_x = int(width)
        scene.render.resolution_y = int(height)
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.film_transparent = False

        dist = span * 3.0
        # 6 views matching standard character & asset inspection: front, front_34, right, back, back_34, left
        view_dirs = [
            ("front", Vector((0.0, -1.0, 0.0))),
            ("front_34", Vector((0.72, -0.72, 0.28)).normalized()),
            ("right", Vector((1.0, 0.0, 0.0))),
            ("back", Vector((0.0, 1.0, 0.0))),
            ("back_34", Vector((-0.72, 0.72, 0.28)).normalized()),
            ("left", Vector((-1.0, 0.0, 0.0))),
        ]
        ordered_paths: list[str] = []
        for vname, vdir in view_dirs:
            cam_obj.location = center + vdir * dist
            look = (center - cam_obj.location).normalized()
            cam_obj.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
            out_file = out_p / f"topo_{vname}.png"
            scene.render.filepath = str(out_file)
            bpy.ops.render.render(write_still=True)
            views_out[vname] = str(out_file)
            ordered_paths.append(str(out_file))

        sheet_path = _stitch_2x3_sheet_blender(ordered_paths, out_p / "topo_6view_sheet.png")
    finally:
        # Restore scene completely
        scene.render.engine = orig_engine
        scene.render.resolution_x = orig_res_x
        scene.render.resolution_y = orig_res_y
        try:
            scene.cycles.samples = orig_samples
        except Exception:
            pass
        scene.camera = orig_cam
        scene.world = orig_world
        for o in temp_objs:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        for m in temp_meshes:
            if m.users == 0:
                bpy.data.meshes.remove(m)
        for mt in temp_mats:
            if mt.users == 0:
                bpy.data.materials.remove(mt)
        for ld in temp_lights:
            if ld.users == 0:
                bpy.data.lights.remove(ld)
        for cd in temp_cams:
            if cd.users == 0:
                bpy.data.cameras.remove(cd)
        if temp_world is not None and temp_world.users == 0:
            bpy.data.worlds.remove(temp_world)
        for o, was_hidden in orig_hide_render.items():
            if o.name in bpy.data.objects:
                o.hide_render = was_hidden

    valid_scores = [d["topologyScore"] for d in per_object if d.get("ok")]
    overall_score = round(float(np.mean(valid_scores)), 2) if valid_scores else 0.0
    total_defects = sum(len(d.get("defects") or []) for d in per_object)

    return {
        "ok": True,
        "overallTopologyScore": overall_score,
        "totalDefects": total_defects,
        "objects": per_object,
        "views": views_out,
        "sheetPath": sheet_path,
    }
