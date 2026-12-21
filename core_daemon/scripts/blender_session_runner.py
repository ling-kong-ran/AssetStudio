"""Managed Stateful Interactive Blender 5.2.2 Session Runner for AssetStudio MCP `model_3d(action='blender_session')`.

Enables true iterative hard-surface sculpting with persistent `.blend` state and 2-second arbitrary-angle close-up QA:
  - op='init':        Create fresh persistent scene.blend (optional initial script) + optional fast captures
  - op='exec':        Load scene.blend, run incremental patch script (edit 1 part/modifier in ~1s!), save scene.blend, optional fast captures + optional fast unbaked preview GLB
  - op='capture':     Load scene.blend, render 1..N uncompressed 1024x768 close-ups aimed at ANY target object/point & angle (or standard 4-view)
  - op='inspect':     Return scene graph (objects, bounds, modifiers, materials, triangle counts)
  - op='bake_export': Apply modifiers, fix outward normals, weld by material, bake clean full-PBR + Normal + AO maps into GLB, render uncompressed 4-view audit
"""
from __future__ import annotations

import json
import math
import runpy
import sys
from pathlib import Path
from typing import Any

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
if len(argv) < 3:
    raise SystemExit("Usage: blender_session_runner.py -- <scene.blend> <req.json> <meta.json>")

BLEND_PATH = Path(argv[0]).resolve()
REQ_PATH = Path(argv[1]).resolve()
META_PATH = Path(argv[2]).resolve()

REQ = json.loads(REQ_PATH.read_text(encoding="utf-8"))
OP = str(REQ.get("op") or "inspect").lower()

BLEND_PATH.parent.mkdir(parents=True, exist_ok=True)
META_PATH.parent.mkdir(parents=True, exist_ok=True)


def _scene_mesh_objects(include_guides: bool = False) -> list[bpy.types.Object]:
    return [
        o for o in bpy.context.scene.objects
        if o.type == "MESH"
        and o.data is not None
        and len(o.data.polygons) > 0
        and (
            include_guides
            or (not o.hide_render and not o.name.startswith("__Blueprint_") and not o.name.startswith("__VH_"))
        )
    ]


def _mix_sock(sockets, ident: str, fallback_idx: int):
    """Safely look up Blender 4+/5+ ShaderNodeMix sockets by identifier instead of brittle numeric indices."""
    for s in sockets:
        if getattr(s, "identifier", "") == ident:
            return s
    return sockets[fallback_idx]


def _safe_shot_name(raw_name: str, idx: int) -> str:
    s = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(raw_name or ""))[:40].strip("_")
    return s or f"shot_{idx + 1}"


def _look_at_euler(cam_loc: Vector, target: Vector) -> Euler:
    direction = target - cam_loc
    if direction.length < 1e-6:
        return Euler((math.pi / 2.0, 0.0, 0.0), "XYZ")
    d_norm = direction.normalized()
    if abs(d_norm.z) > 0.9995:
        return Euler((0.0 if d_norm.z < 0 else math.pi, 0.0, math.pi / 2.0), "XYZ")
    return d_norm.to_track_quat("-Z", "Y").to_euler()


def _ortho_scale_for_view(view_kind: str, meshes: list[bpy.types.Object], w: int, h: int, margin: float, fallback_span: float) -> float:
    """Compute ortho_scale for both wide and tall assets."""
    if not meshes:
        return fallback_span * margin * max(1.0, float(w) / max(1.0, float(h)))
    mn, mx = _world_bounds(meshes)
    sx, sy, sz = max(0.05, mx.x - mn.x), max(0.05, mx.y - mn.y), max(0.05, mx.z - mn.z)
    if view_kind == "top":
        vw, vh = sy, sx  # top camera rotated 90 deg Z: horizontal=Y, vertical=X
    elif view_kind in ("side", "side_left"):
        vw, vh = sy, sz
    else:  # front
        vw, vh = sx, sz
    aspect = float(w) / max(1.0, float(h))
    return max(vw, vh * aspect) * margin


def _import_voxel_mesh_npz(
    npz_path: str | Path,
    *,
    object_name: str = "Carved_BaseMesh",
    hide_render: bool = False,
) -> dict:
    """Import a watertight all-quad SDF Surface Nets mesh produced by `core_daemon.voxel_carving`."""
    import numpy as np

    p = Path(str(npz_path))
    if not p.is_file():
        return {"created": False, "reason": f"Voxel mesh npz not found: {p}"}
    with np.load(p, allow_pickle=False) as data:
        verts = data["verts"].tolist()
        quads = data["quads"].tolist()
    if not verts or not quads:
        return {"created": False, "reason": "Empty voxel mesh npz"}

    # Remove prior object with same name
    old = bpy.data.objects.get(object_name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)

    me = bpy.data.meshes.new(object_name)
    me.from_pydata(verts, [], quads)
    me.update(calc_edges=True)
    for poly in me.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(object_name, me)
    bpy.context.collection.objects.link(obj)
    obj.hide_render = bool(hide_render)
    bpy.context.view_layer.update()
    mn, mx = _world_bounds([obj])
    return {
        "created": True,
        "mode": "voxel_sdf_surface_nets",
        "objectName": obj.name,
        "vertices": len(me.vertices),
        "quads": sum(1 for poly in me.polygons if len(poly.vertices) == 4),
        "triangles": sum(max(1, len(poly.vertices) - 2) for poly in me.polygons),
        "hideRender": bool(hide_render),
        "bounds": {
            "min": [round(mn.x, 4), round(mn.y, 4), round(mn.z, 4)],
            "max": [round(mx.x, 4), round(mx.y, 4), round(mx.z, 4)],
            "size": [round(mx.x - mn.x, 4), round(mx.y - mn.y, 4), round(mx.z - mn.z, 4)],
        },
    }


def _build_visual_hull_guide(vh_spec: dict, target_length: float | None = None, z_origin: float = 0.0) -> dict:
    """Build a 3D multi-view Visual Hull envelope (prefers 6-view/3-view SDF Voxel Carving `.npz`
    when provided; otherwise performs 3-view polygon extrusion + Boolean intersection).
    """
    as_base = bool(vh_spec.get("asBaseMesh", False))
    obj_name = str(vh_spec.get("objectName") or ("Carved_BaseMesh" if as_base else "__Blueprint_VisualHull"))
    if not as_base:
        for o in list(bpy.context.scene.objects):
            if o.name.startswith("__Blueprint_") or o.name.startswith("__VH_"):
                bpy.data.objects.remove(o, do_unlink=True)

    voxel_npz = vh_spec.get("voxelMeshNpz") or vh_spec.get("npzPath")
    if voxel_npz:
        info = _import_voxel_mesh_npz(voxel_npz, object_name=obj_name, hide_render=not as_base)
        if info.get("created"):
            for k in ("viewsUsed", "meanSilhouetteIoU", "perViewIoU", "isWatertight", "resolution"):
                if k in vh_spec:
                    info[k] = vh_spec[k]
            return info

    if target_length is None or float(target_length) <= 0.0:
        raise ValueError("targetLength is required and must be > 0")
    views = vh_spec.get("views") or {}
    L = float(target_length)
    pad = L * 1.4

    def _extrude_poly(name: str, pts_2d: list[list[float]], plane: str) -> bpy.types.Object | None:
        if not pts_2d or len(pts_2d) < 6:
            return None
        bm = bmesh.new()
        verts_a, verts_b = [], []
        for a, b in pts_2d:
            if plane == "XY":
                p0 = (a * L, b * L, z_origin - pad)
                p1 = (a * L, b * L, z_origin + pad)
            elif plane == "YZ":
                p0 = (-pad, a * L, z_origin + b * L)
                p1 = ( pad, a * L, z_origin + b * L)
            else:  # XZ
                p0 = (a * L, -pad, z_origin + b * L)
                p1 = (a * L,  pad, z_origin + b * L)
            verts_a.append(bm.verts.new(p0))
            verts_b.append(bm.verts.new(p1))
        n = len(verts_a)
        for i in range(n):
            ni = (i + 1) % n
            try:
                bm.faces.new((verts_a[i], verts_a[ni], verts_b[ni], verts_b[i]))
            except ValueError:
                pass
        try:
            bm.faces.new(list(reversed(verts_a)))
            bm.faces.new(verts_b)
        except ValueError:
            pass
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        obj = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(obj)
        return obj

    prisms = []
    if "top" in views and views["top"].get("polyXY"):
        o = _extrude_poly("__VH_Top", views["top"]["polyXY"], "XY")
        if o:
            prisms.append(o)
    if "side" in views and views["side"].get("polyYZ"):
        o = _extrude_poly("__VH_Side", views["side"]["polyYZ"], "YZ")
        if o:
            prisms.append(o)
    if "front" in views and views["front"].get("polyXZ"):
        o = _extrude_poly("__VH_Front", views["front"]["polyXZ"], "XZ")
        if o:
            prisms.append(o)
    if not prisms:
        return {"created": False, "reason": "No valid silhouette polygons"}

    base = prisms[0]
    base.name = "__Blueprint_VisualHull"
    bpy.context.view_layer.objects.active = base
    for other in prisms[1:]:
        mod = base.modifiers.new(f"Bool_{other.name}", "BOOLEAN")
        mod.operation = "INTERSECT"
        mod.solver = "FLOAT"
        mod.object = other
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            mod.solver = "EXACT"
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception:
                pass
        bpy.data.objects.remove(other, do_unlink=True)

    # Mark guide invisible to final renders/bake while keeping it in scene.blend for scripting reference!
    base.hide_render = True
    mn, mx = _world_bounds([base])
    return {
        "created": True,
        "objectName": base.name,
        "triangles": sum(max(1, len(p.vertices) - 2) for p in base.data.polygons),
        "bounds": {
            "min": [round(mn.x, 3), round(mn.y, 3), round(mn.z, 3)],
            "max": [round(mx.x, 3), round(mx.y, 3), round(mx.z, 3)],
            "size": [round(mx.x - mn.x, 3), round(mx.y - mn.y, 3), round(mx.z - mn.z, 3)],
        },
    }


def _world_bounds(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mn.x = min(mn.x, wc.x)
            mn.y = min(mn.y, wc.y)
            mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x)
            mx.y = max(mx.y, wc.y)
            mx.z = max(mx.z, wc.z)
    if mn.x > mx.x:
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.0))
    return mn, mx


def _resolve_target_meshes(target, all_meshes: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """Resolve an exact target object name, list of exact object names, or 'all'/'*'."""
    if target is None:
        return list(all_meshes)
    by_name = {o.name: o for o in all_meshes}
    if isinstance(target, str):
        tok = target.strip()
        if not tok or tok.lower() in ("all", "*"):
            return list(all_meshes)
        obj = by_name.get(tok)
        if obj is None:
            raise ValueError(f"Requested target object not found: {tok!r} (available: {sorted(by_name)})")
        return [obj]
    if isinstance(target, list) and all(isinstance(x, str) for x in target):
        if not target:
            raise ValueError("Requested target object list is empty")
        missing = [t for t in target if t not in by_name]
        if missing:
            raise ValueError(f"Requested target object(s) not found: {missing!r} (available: {sorted(by_name)})")
        return [by_name[t] for t in target]
    raise ValueError(f"Invalid target specification: {target!r} (expected object name, list of names, [x,y,z], or 'all')")


def _resolve_exact_objects(names: list, all_meshes: list[bpy.types.Object], field_name: str) -> list[bpy.types.Object]:
    """Resolve a list of exact object names; raise ValueError if any name does not exist."""
    if not names:
        return []
    by_name = {o.name: o for o in all_meshes}
    req = [str(x) for x in names]
    missing = [n for n in req if n not in by_name]
    if missing:
        raise ValueError(f"{field_name} references unknown object(s): {missing!r} (available: {sorted(by_name)})")
    return [by_name[n] for n in req]


def _resolve_target_bounds(target, all_meshes: list[bpy.types.Object]) -> tuple[Vector, float]:
    """Return (center_point, span) for an exact object name, list of exact names, [x,y,z] point, or 'all'."""
    if isinstance(target, (list, tuple)) and len(target) == 3 and all(isinstance(v, (int, float)) for v in target):
        return Vector((float(target[0]), float(target[1]), float(target[2]))), 1.0
    matched = _resolve_target_meshes(target, all_meshes)
    mn, mx = _world_bounds(matched)
    is_all = target is None or (isinstance(target, str) and target.strip().lower() in ("", "all", "*"))
    span = max(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z, 0.35 if is_all else 0.25)
    return 0.5 * (mn + mx), span


def _summarize_scene() -> dict:
    meshes = _scene_mesh_objects()
    mn, mx = _world_bounds(meshes) if meshes else (Vector((0, 0, 0)), Vector((0, 0, 0)))
    objs_info = []
    total_tris = 0
    for o in meshes:
        omn, omx = _world_bounds([o])
        tris = sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
        total_tris += tris
        objs_info.append({
            "name": o.name,
            "triangles": tris,
            "modifiers": [m.type for m in o.modifiers],
            "materials": [m.name for m in o.data.materials if m],
            "center": [round(0.5 * (omn.x + omx.x), 3), round(0.5 * (omn.y + omx.y), 3), round(0.5 * (omn.z + omx.z), 3)],
            "size": [round(omx.x - omn.x, 3), round(omx.y - omn.y, 3), round(omx.z - omn.z, 3)],
        })
    return {
        "meshCount": len(meshes),
        "triangles": total_tris,
        "bounds": {
            "min": [round(mn.x, 3), round(mn.y, 3), round(mn.z, 3)],
            "max": [round(mx.x, 3), round(mx.y, 3), round(mx.z, 3)],
            "width": round(mx.x - mn.x, 3),
            "depth": round(mx.y - mn.y, 3),
            "height": round(mx.z - mn.z, 3),
        },
        "objects": objs_info[:120],
    }


def _setup_studio_lighting_and_cam(
    scene: bpy.types.Scene,
    center: Vector,
    span: float,
    samples: int = 16,
    studio_lighting: dict | None = None,
):
    # Clean previous temporary studio rig so scene.blend stays clean!
    for o in list(scene.objects):
        if o.name.startswith("__SessionStudio_"):
            bpy.data.objects.remove(o, do_unlink=True)

    sl = studio_lighting if isinstance(studio_lighting, dict) else (REQ.get("studio_lighting") if isinstance(REQ.get("studio_lighting"), dict) else None)
    w_str = max(0.35, min(1.45, float(sl.get("worldStrength", 0.80)))) if sl else 0.80
    w_tint = sl.get("worldTintRGB") if (sl and isinstance(sl.get("worldTintRGB"), (list, tuple)) and len(sl.get("worldTintRGB")) == 3) else [1.0, 1.0, 1.0]
    tr, tg, tb = [max(0.88, min(1.12, float(c))) for c in w_tint]

    world = bpy.data.worlds.get("__SessionStudioWorld__") or bpy.data.worlds.new("__SessionStudioWorld__")
    scene.world = world
    if not world.node_tree and hasattr(world, "use_nodes"):
        world.use_nodes = True
    w_nt = world.node_tree
    w_nt.nodes.clear()
    bg_refl = w_nt.nodes.new("ShaderNodeBackground")
    bg_refl.inputs["Color"].default_value = (0.33 * tr, 0.31 * tg, 0.29 * tb, 1.0)
    bg_refl.inputs["Strength"].default_value = w_str
    bg_cam = w_nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.98, 0.98, 0.99, 1.0)
    bg_cam.inputs["Strength"].default_value = 3.2
    lp = w_nt.nodes.new("ShaderNodeLightPath")
    mx = w_nt.nodes.new("ShaderNodeMixShader")
    w_out = w_nt.nodes.new("ShaderNodeOutputWorld")
    w_nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
    w_nt.links.new(bg_refl.outputs[0], mx.inputs[1])
    w_nt.links.new(bg_cam.outputs[0], mx.inputs[2])
    w_nt.links.new(mx.outputs[0], w_out.inputs[0])

    def _add_light(tag: str, energy: float, loc: Vector, rot_euler: Euler, size: float):
        ld = bpy.data.lights.new(f"__SessionStudio_{tag}", type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(f"__SessionStudio_{tag}", ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = rot_euler

    ls = max(0.45, span / 5.2)
    if sl and sl.get("keyAzimuthDeg") is not None:
        raw_az = max(-110.0, min(110.0, float(sl.get("keyAzimuthDeg", -38.0))))
        key_az = math.radians(raw_az)
        key_el = math.radians(max(24.0, min(46.0, float(sl.get("keyElevationDeg", 42.0)))))
        key_e = max(180.0, min(320.0, float(sl.get("keyEnergy", 275.0))))
        fill_e = max(210.0, min(320.0, float(sl.get("fillEnergy", 245.0))))
        rim_e = max(180.0, min(320.0, float(sl.get("rimEnergy", 255.0))))
        key_sz = max(4.5, min(7.5, float(sl.get("keySize", 5.6))))
        rad = 5.4 * ls
        k_loc = center + Vector((rad * math.cos(key_el) * math.sin(key_az), -rad * math.cos(key_el) * math.cos(key_az), rad * math.sin(key_el)))
        fill_az = key_az + math.radians(118.0)
        fill_el = math.radians(38.0)
        f_loc = center + Vector((rad * math.cos(fill_el) * math.sin(fill_az), -rad * math.cos(fill_el) * math.cos(fill_az), rad * math.sin(fill_el)))
        rim_az = key_az + math.radians(198.0)
        rim_el = math.radians(44.0)
        r_loc = center + Vector((rad * math.cos(rim_el) * math.sin(rim_az), -rad * math.cos(rim_el) * math.cos(rim_az), rad * math.sin(rim_el)))
        _add_light("Key", key_e * (ls ** 2), k_loc, _look_at_euler(k_loc, center), key_sz * ls)
        _add_light("Fill", fill_e * (ls ** 2), f_loc, _look_at_euler(f_loc, center), (key_sz + 0.8) * ls)
        _add_light("Rim", rim_e * (ls ** 2), r_loc, _look_at_euler(r_loc, center), key_sz * ls)
    else:
        _add_light("Key", 270 * (ls ** 2), center + Vector((-3.2, -1.8, 3.8)) * ls, Euler(tuple(math.radians(a) for a in (42, -12, -32)), "XYZ"), 5.6 * ls)
        _add_light("Fill", 250 * (ls ** 2), center + Vector((3.8, 0.2, 3.4)) * ls, Euler(tuple(math.radians(a) for a in (48, 0, 80)), "XYZ"), 5.6 * ls)
        _add_light("Rim", 260 * (ls ** 2), center + Vector((-0.5, 3.8, 4.0)) * ls, Euler(tuple(math.radians(a) for a in (-36, 0, 175)), "XYZ"), 5.4 * ls)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(8, min(64, int(samples)))
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 0
    scene.view_settings.view_transform = "AgX"

    cam_data = bpy.data.cameras.new("__SessionStudio_Cam")
    cam = bpy.data.objects.new("__SessionStudio_Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam, cam_data


def _cleanup_studio_rig(scene: bpy.types.Scene):
    for o in list(scene.objects):
        if o.name.startswith("__SessionStudio_"):
            odata = o.data
            otype = o.type
            bpy.data.objects.remove(o, do_unlink=True)
            if odata is not None and odata.users == 0:
                if otype == "LIGHT":
                    bpy.data.lights.remove(odata)
                elif otype == "CAMERA":
                    bpy.data.cameras.remove(odata)


def _render_shots(shots: list[dict], out_dir: Path, default_samples: int = 14) -> dict[str, str]:
    scene = bpy.context.scene
    meshes = _scene_mesh_objects()
    if not meshes or not shots:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()
    all_center, all_span = _resolve_target_bounds("all", meshes)
    cam, cam_data = _setup_studio_lighting_and_cam(scene, all_center, all_span, samples=default_samples)
    captured: dict[str, str] = {}

    try:
        for idx, sh in enumerate(shots):
            if not isinstance(sh, dict):
                continue
            name = _safe_shot_name(str(sh.get("name") or f"shot_{idx+1}"), idx)
            target = sh.get("target", "all")
            t_center, t_span = _resolve_target_bounds(target, meshes)
            if sh.get("span"):
                t_span = float(sh["span"])
            w = max(256, min(2048, int(sh.get("width", 1024))))
            h = max(256, min(2048, int(sh.get("height", 768))))
            scene.render.resolution_x = w
            scene.render.resolution_y = h
            shot_samples = int(sh["samples"]) if sh.get("samples") else int(default_samples)
            scene.cycles.samples = max(4, min(64, shot_samples))

            # Hide specified objects if requested (exact object names; preserve pre-existing hide_render in try/finally)
            hide_objs = _resolve_exact_objects(sh.get("hide_objects") or [], meshes, f"shots[{idx}].hide_objects")
            hidden_prev: list[tuple[bpy.types.Object, bool]] = []
            try:
                for o in hide_objs:
                    hidden_prev.append((o, bool(o.hide_render)))
                    o.hide_render = True

                preset = str(sh.get("preset") or "").lower()
                is_point_target = isinstance(target, (list, tuple)) and len(target) == 3 and all(isinstance(v, (int, float)) for v in target)
                target_meshes = meshes if is_point_target else _resolve_target_meshes(target, meshes)
                if preset == "top":
                    cam.location = t_center + Vector((0.0, 0.0, t_span * 2.2))
                    cam.rotation_euler = Euler((0.0, 0.0, math.pi / 2.0), "XYZ")
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.32))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("top", target_meshes, w, h, margin, t_span))
                elif preset == "front":
                    el_f = math.radians(float(sh.get("elevation_deg", 0.0)))
                    dist_f = t_span * 2.2
                    cam.location = t_center + Vector((0.0, -dist_f * math.cos(el_f), dist_f * math.sin(el_f)))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.30))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("front", target_meshes, w, h, margin, t_span))
                elif preset == "side":
                    cam.location = t_center + Vector((t_span * 2.2, 0.0, 0.0))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.28))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("side", target_meshes, w, h, margin, t_span))
                elif preset == "side_left":
                    cam.location = t_center + Vector((-t_span * 2.2, 0.0, 0.0))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.28))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("side_left", target_meshes, w, h, margin, t_span))
                else:
                    az = math.radians(float(sh.get("azimuth_deg", 42.0)))
                    el = math.radians(float(sh.get("elevation_deg", 28.0)))
                    dist = t_span * float(sh.get("distance_mult", 1.65))
                    if sh.get("camera_pos"):
                        cp = sh["camera_pos"]
                        cam.location = Vector((float(cp[0]), float(cp[1]), float(cp[2])))
                    else:
                        cam.location = t_center + Vector((
                            dist * math.cos(el) * math.sin(az),
                            -dist * math.cos(el) * math.cos(az),
                            dist * math.sin(el),
                        ))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    if bool(sh.get("ortho", False)):
                        cam_data.type = "ORTHO"
                        cam_data.ortho_scale = float(sh.get("ortho_scale") or (t_span * 1.25 * max(1.0, float(w) / max(1.0, float(h)))))
                    else:
                        cam_data.type = "PERSP"
                        cam_data.lens = float(sh.get("lens", 52.0))

                fp = (out_dir / f"shot_{name}.png").resolve()
                if not fp.is_relative_to(out_dir_resolved):
                    raise ValueError(f"Unsafe shot output path rejected: {name}")
                scene.render.filepath = str(fp)
                bpy.ops.render.render(write_still=True)
                captured[name] = str(fp)
            finally:
                for o, prev_hide in hidden_prev:
                    o.hide_render = prev_hide
    finally:
        _cleanup_studio_rig(scene)
    return captured


def _render_part_id_views(shots: list[dict], out_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Fast (<0.4s total) flat-color Workbench Part-ID pass matching `_render_shots` cameras 1:1.

    Encodes each source mesh object's integer ID `1..N` directly into exact RGB `(id & 255, (id>>8)&255, 0)`
    with AA=OFF, dithering=0, Standard color transform so `blueprint_vision` attributes every 2D hotspot
    to the exact Blender source 3D object name(s).
    """
    scene = bpy.context.scene
    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes or not shots:
        return {}, {}
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()
    all_center, all_span = _resolve_target_bounds("all", meshes)
    cam, cam_data = _setup_studio_lighting_and_cam(scene, all_center, all_span, samples=4)

    prev_engine = scene.render.engine
    prev_vt = scene.view_settings.view_transform
    prev_look = scene.view_settings.look
    prev_exp = scene.view_settings.exposure
    prev_dither = scene.render.dither_intensity
    prev_light = scene.display.shading.light
    prev_ctype = scene.display.shading.color_type
    prev_aa = scene.display.render_aa
    prev_world = scene.world
    prev_colors = {o.name: tuple(o.color) for o in meshes}

    legend: dict[str, str] = {}
    id_views: dict[str, str] = {}
    black_world = bpy.data.worlds.new("_AS_PartId_BlackWorld")
    black_world.use_nodes = False
    black_world.color = (0.0, 0.0, 0.0)

    def _srgb_byte_to_lin(b_val: int) -> float:
        s = max(0, min(255, int(b_val))) / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    # Workbench needs a real OpenGL GPU and crashes Blender on virtual / headless ones. With
    # REQ["safe_render"] (set by the host after such a crash) the same flat-ID pass is rendered
    # with Cycles on the CPU: object colour as emission, 1 sample, no pixel filter, no denoise.
    safe_render = bool(REQ.get("safe_render"))
    id_mat = None
    prev_cycles: dict[str, Any] = {}
    try:
        if safe_render:
            scene.render.engine = "CYCLES"
            cyc = scene.cycles
            for attr, val in (("device", "CPU"), ("samples", 1), ("use_adaptive_sampling", False), ("use_denoising", False),
                              ("filter_width", 0.01), ("max_bounces", 0), ("pixel_filter_type", "BOX")):
                if hasattr(cyc, attr):
                    prev_cycles[attr] = getattr(cyc, attr)
                    try:
                        setattr(cyc, attr, val)
                    except Exception:
                        pass
            id_mat = bpy.data.materials.new("_AS_PartId_Emission")
            id_mat.use_nodes = True
            nt = id_mat.node_tree
            nt.nodes.clear()
            n_info = nt.nodes.new("ShaderNodeObjectInfo")
            n_emit = nt.nodes.new("ShaderNodeEmission")
            n_out = nt.nodes.new("ShaderNodeOutputMaterial")
            n_emit.inputs["Strength"].default_value = 1.0
            nt.links.new(n_info.outputs["Color"], n_emit.inputs["Color"])
            nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])
            bpy.context.view_layer.material_override = id_mat
        else:
            scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "FLAT"
        scene.display.shading.color_type = "OBJECT"
        scene.display.render_aa = "OFF"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.render.dither_intensity = 0.0
        scene.world = black_world

        for pid, o in enumerate(meshes, start=1):
            legend[str(pid)] = o.name
            o.color = (
                _srgb_byte_to_lin(pid & 255),
                _srgb_byte_to_lin((pid >> 8) & 255),
                _srgb_byte_to_lin((pid >> 16) & 255),
                1.0,
            )

        for idx, sh in enumerate(shots):
            if not isinstance(sh, dict):
                continue
            name = _safe_shot_name(str(sh.get("name") or f"shot_{idx+1}"), idx)
            target = sh.get("target", "all")
            t_center, t_span = _resolve_target_bounds(target, meshes)
            if sh.get("span"):
                t_span = float(sh["span"])
            w = max(256, min(1024, int(sh.get("width", 1024))))
            h = max(256, min(1024, int(sh.get("height", 768))))
            scene.render.resolution_x = w
            scene.render.resolution_y = h

            hide_objs = _resolve_exact_objects(sh.get("hide_objects") or [], meshes, f"shots[{idx}].hide_objects")
            hidden_prev: list[tuple[bpy.types.Object, bool]] = []
            try:
                for o in hide_objs:
                    hidden_prev.append((o, bool(o.hide_render)))
                    o.hide_render = True
                preset = str(sh.get("preset") or "").lower()
                is_point_target = isinstance(target, (list, tuple)) and len(target) == 3 and all(isinstance(v, (int, float)) for v in target)
                target_meshes = meshes if is_point_target else _resolve_target_meshes(target, meshes)
                if preset == "top":
                    cam.location = t_center + Vector((0.0, 0.0, t_span * 2.2))
                    cam.rotation_euler = Euler((0.0, 0.0, math.pi / 2.0), "XYZ")
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.32))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("top", target_meshes, w, h, margin, t_span))
                elif preset == "front":
                    el_f = math.radians(float(sh.get("elevation_deg", 0.0)))
                    dist_f = t_span * 2.2
                    cam.location = t_center + Vector((0.0, -dist_f * math.cos(el_f), dist_f * math.sin(el_f)))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.30))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("front", target_meshes, w, h, margin, t_span))
                elif preset == "side":
                    cam.location = t_center + Vector((t_span * 2.2, 0.0, 0.0))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.28))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("side", target_meshes, w, h, margin, t_span))
                elif preset == "side_left":
                    cam.location = t_center + Vector((-t_span * 2.2, 0.0, 0.0))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    cam_data.type = "ORTHO"
                    margin = float(sh.get("ortho_margin", 1.28))
                    cam_data.ortho_scale = float(sh.get("ortho_scale") or _ortho_scale_for_view("side_left", target_meshes, w, h, margin, t_span))
                else:
                    az = math.radians(float(sh.get("azimuth_deg", 42.0)))
                    el = math.radians(float(sh.get("elevation_deg", 28.0)))
                    dist = t_span * float(sh.get("distance_mult", 1.65))
                    if sh.get("camera_pos"):
                        cp = sh["camera_pos"]
                        cam.location = Vector((float(cp[0]), float(cp[1]), float(cp[2])))
                    else:
                        cam.location = t_center + Vector((
                            dist * math.cos(el) * math.sin(az),
                            -dist * math.cos(el) * math.cos(az),
                            dist * math.sin(el),
                        ))
                    cam.rotation_euler = _look_at_euler(cam.location, t_center)
                    if bool(sh.get("ortho", False)):
                        cam_data.type = "ORTHO"
                        cam_data.ortho_scale = float(sh.get("ortho_scale") or (t_span * 1.25 * max(1.0, float(w) / max(1.0, float(h)))))
                    else:
                        cam_data.type = "PERSP"
                        cam_data.lens = float(sh.get("lens", 52.0))

                fp = (out_dir / f"partid_{name}.png").resolve()
                if not fp.is_relative_to(out_dir_resolved):
                    continue
                scene.render.filepath = str(fp)
                bpy.ops.render.render(write_still=True)
                id_views[name] = str(fp)
            finally:
                for o, prev_hide in hidden_prev:
                    o.hide_render = prev_hide
    except Exception:
        pass
    finally:
        for o in meshes:
            if o.name in prev_colors:
                o.color = prev_colors[o.name]
        scene.render.engine = prev_engine
        scene.display.shading.light = prev_light
        scene.display.shading.color_type = prev_ctype
        scene.display.render_aa = prev_aa
        scene.view_settings.view_transform = prev_vt
        scene.view_settings.look = prev_look
        scene.view_settings.exposure = prev_exp
        scene.render.dither_intensity = prev_dither
        scene.world = prev_world
        if safe_render:
            bpy.context.view_layer.material_override = None
            for attr, val in prev_cycles.items():
                try:
                    setattr(scene.cycles, attr, val)
                except Exception:
                    pass
            if id_mat is not None:
                try:
                    bpy.data.materials.remove(id_mat, do_unlink=True)
                except Exception:
                    pass
        try:
            bpy.data.worlds.remove(black_world, do_unlink=True)
        except Exception:
            pass
        _cleanup_studio_rig(scene)
    return id_views, legend


def _build_world_bvh_for_objects(objs: list[bpy.types.Object], depsgraph) -> Any:
    """Build one combined world-space BVHTree from evaluated meshes of `objs`."""
    from mathutils.bvhtree import BVHTree

    verts_all: list[Vector] = []
    polys_all: list[tuple[int, int, int]] = []
    for o in objs:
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


def _eval_world_verts(obj: bpy.types.Object, depsgraph) -> list[Vector]:
    oe = obj.evaluated_get(depsgraph)
    me = oe.to_mesh()
    try:
        if not me or not me.vertices:
            return []
        mw = oe.matrix_world
        return [mw @ v.co for v in me.vertices]
    finally:
        oe.to_mesh_clear()


def _audit_3d_interfaces() -> dict[str, Any]:
    """Zero-LLM 3D Evaluated-Mesh BVH Interface & Assembly Auditor.

    Measures real geometric defects directly on Blender's evaluated meshes in millimeters:
      1. Step and gap at explicitly declared flush joints
      2. Surface offset, exposed ends and floating vertices
      3. Attachment contact and overhang relative to the selected host
      4. Closed-manifold inverted winding & `doubleSided` backface-culling masking audit
    """
    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"ok": True, "checkedParts": 0, "defects": [], "measurements": []}

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    by_name = {o.name: o for o in meshes}

    # Identify possible hosts from geometry, excluding declared attachments.
    secondary_ifaces = {"surface_panel", "host_mount", "flush_joint"}
    vol_scored: list[tuple[float, bpy.types.Object]] = []
    for o in meshes:
        iface_o = str(o.get("as_interface_type") or "")
        if iface_o in secondary_ifaces:
            continue
        mn, mx = _world_bounds([o])
        vol = max(0.0, (mx.x - mn.x) * (mx.y - mn.y) * (mx.z - mn.z))
        vol_scored.append((vol, o))
    vol_scored.sort(key=lambda t: t[0], reverse=True)
    if vol_scored:
        max_vol = max(1e-6, vol_scored[0][0])
        primary_shells = [o for v, o in vol_scored[:6] if v >= 0.18 * max_vol]
        if not primary_shells:
            primary_shells = [vol_scored[0][1]]
    else:
        primary_shells = []

    hull_bvh_cache: dict[str, Any] = {}

    def _get_bvh(host_objs: list[bpy.types.Object]) -> Any:
        key = "|".join(sorted(o.name for o in host_objs))
        if key not in hull_bvh_cache:
            hull_bvh_cache[key] = _build_world_bvh_for_objects(host_objs, depsgraph)
        return hull_bvh_cache[key]

    defects: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []

    # Only the construction contract defines which interfaces should be flush.
    flush_joints = [o for o in meshes if o.get("as_interface_type") == "flush_joint"]
    for cb in flush_joints:
        host_hint = str(cb.get("as_host_name") or "").strip()
        names = [part.strip() for part in host_hint.split(",") if part.strip()]
        host_surfaces = [by_name[k] for k in names if k in by_name and by_name[k] != cb]
        if not host_surfaces:
            continue
        host_verts: list[Vector] = []
        for dp in host_surfaces:
            host_verts.extend(_eval_world_verts(dp, depsgraph))
        cb_vs = _eval_world_verts(cb, depsgraph)
        if not cb_vs or not host_verts:
            continue
        host_label_j = host_hint or host_surfaces[0].name
        y_cb_min = min(v.y for v in cb_vs)
        y_cb_max = max(v.y for v in cb_vs)
        z_cb_top = max(v.z for v in cb_vs)
        z_cb_bot = min(v.z for v in cb_vs)
        fore_zs = [v.z for v in host_verts if (y_cb_min - 0.065) <= v.y <= (y_cb_min + 0.015)]
        aft_zs = [v.z for v in host_verts if (y_cb_max - 0.015) <= v.y <= (y_cb_max + 0.065)]
        if not fore_zs:
            fore_zs = [v.z for v in host_verts if (y_cb_min - 0.18) <= v.y <= (y_cb_min + 0.02)]
        if not aft_zs:
            aft_zs = [v.z for v in host_verts if (y_cb_max - 0.02) <= v.y <= (y_cb_max + 0.18)]
        fore_top = sorted(fore_zs)[int(0.95 * (len(fore_zs) - 1))] if fore_zs else z_cb_top
        aft_top = sorted(aft_zs)[int(0.95 * (len(aft_zs) - 1))] if aft_zs else z_cb_top
        cb_fore_zs = [v.z for v in cb_vs if v.y <= 0.5 * (y_cb_min + y_cb_max)]
        cb_aft_zs = [v.z for v in cb_vs if v.y >= 0.5 * (y_cb_min + y_cb_max)]
        z_cb_fore_top = max(cb_fore_zs) if cb_fore_zs else z_cb_top
        z_cb_aft_top = max(cb_aft_zs) if cb_aft_zs else z_cb_top
        fore_step_mm = round((z_cb_fore_top - fore_top) * 1000.0, 1)
        aft_step_mm = round((z_cb_aft_top - aft_top) * 1000.0, 1)
        under_gap_mm = round(max(0.0, (z_cb_bot - max(fore_top, aft_top)) * 1000.0), 1)
        max_step = max(abs(fore_step_mm), abs(aft_step_mm))
        max_allow = float(cb.get("as_max_proud_mm", 12.0))
        iface_j = "flush_joint"
        measurements.append({
            "partName": cb.name,
            "hostName": host_label_j,
            "interfaceType": iface_j,
            "foreStepMm": fore_step_mm,
            "aftStepMm": aft_step_mm,
            "underGapMm": under_gap_mm,
        })
        if max_step > max(18.0, max_allow * 1.5) or under_gap_mm > 6.0:
            defects.append({
                "zone": "TOP",
                "severity": "P0",
                "partName": cb.name,
                "hostName": host_label_j,
                "interfaceType": iface_j,
                "measurementMm": {"foreStepMm": fore_step_mm, "aftStepMm": aft_step_mm, "underGapMm": under_gap_mm},
                "defect": f"3D接口实测：接缝件 {cb.name} 顶面相对前后基面分别凸出 {fore_step_mm:+.1f}mm / {aft_step_mm:+.1f}mm（底隙 {under_gap_mm:.1f}mm），形成明显硬台阶黑边。",
                "geometryFix": f"降低 {cb.name} 截面高度并沿基面局部切平面斜率落座（容差 {max_allow:g}mm）。",
            })
        elif max_step > max_allow:
            defects.append({
                "zone": "TOP",
                "severity": "P1",
                "partName": cb.name,
                "hostName": host_label_j,
                "interfaceType": iface_j,
                "measurementMm": {"foreStepMm": fore_step_mm, "aftStepMm": aft_step_mm, "underGapMm": under_gap_mm},
                "defect": f"3D接口实测：接缝件 {cb.name} 相对前后基面凸出 {fore_step_mm:+.1f}mm / {aft_step_mm:+.1f}mm（超过 {max_allow:.0f}mm 容差）。",
                "geometryFix": f"微调 {cb.name} 高度与倾角使两端平滑齐平基面。",
            })

    # 2 & 3. Surface-Conforming Panels / Inlays & Host-Mounted Attachments (driven by explicit `as_interface_type`!)
    for o in meshes:
        if o in primary_shells or o in flush_joints:
            continue
        iface = str(o.get("as_interface_type") or "")
        if iface not in {"surface_panel", "host_mount"}:
            continue
        host_name = str(o.get("as_host_name") or "")
        if host_name:
            host_tokens = [h.strip() for h in host_name.split(",") if h.strip()]
            host_objs = [by_name[h] for h in host_tokens if h in by_name and by_name[h] != o]
        else:
            host_objs = [h for h in primary_shells if h != o]
        if not host_objs:
            continue
        bvh = _get_bvh(host_objs)
        if bvh is None:
            continue
        vs = _eval_world_verts(o, depsgraph)
        if len(vs) < 4:
            continue
        # Sample evenly + always include extreme Y/Z/X tip vertices so protruding tips are never missed!
        step = max(1, len(vs) // 360)
        sample_vs = vs[::step]
        sample_vs.extend([
            min(vs, key=lambda v: v.y), max(vs, key=lambda v: v.y),
            min(vs, key=lambda v: v.z), max(vs, key=lambda v: v.z),
            min(vs, key=lambda v: abs(v.x)), max(vs, key=lambda v: abs(v.x)),
        ])
        dists_mm: list[float] = []
        outward_mm: list[float] = []
        for p in sample_vs:
            loc, nrm, _idx, dist = bvh.find_nearest(p)
            if loc is None:
                continue
            d_mm = float(dist) * 1000.0
            dists_mm.append(d_mm)
            sgn = 1.0 if (p - loc).dot(nrm) >= 0.0 else -1.0
            outward_mm.append(sgn * d_mm)
        if not dists_mm:
            continue
        dists_mm.sort()
        out_pos = sorted(max(0.0, d) for d in outward_mm)
        min_d = round(dists_mm[0], 1)
        # If vertex sampling showed > 0 gap, check exact triangle-triangle BVH overlap (catches solid intersections!)
        if min_d > 2.0:
            part_bvh = _build_world_bvh_for_objects([o], depsgraph)
            if part_bvh is not None and len(part_bvh.overlap(bvh)) > 0:
                min_d = 0.0
        med_out = round(out_pos[len(out_pos) // 2], 1)
        p95_out = round(out_pos[int(0.95 * (len(out_pos) - 1))], 1)
        max_out = round(out_pos[-1], 1)
        max_proud = float(o.get("as_max_proud_mm", 32.0 if iface == "surface_panel" else 62.0))
        float_pct = round(sum(1 for d in out_pos if d > max_proud) / max(1, len(out_pos)) * 100.0, 1)

        host_label = host_name or (host_objs[0].name if len(host_objs) == 1 else "hosts")
        measurements.append({
            "partName": o.name,
            "hostName": host_label,
            "interfaceType": iface,
            "minDistMm": min_d,
            "medianProudMm": med_out,
            "p95ProudMm": p95_out,
            "maxProudMm": max_out,
            "overThresholdPct": float_pct,
        })

        # Check the second host when declared.
        sec_name = str(o.get("as_host_secondary") or "")
        if sec_name and sec_name in by_name:
            sec_bvh = _get_bvh([by_name[sec_name]])
            if sec_bvh is not None:
                sec_min = min((float(sec_bvh.find_nearest(p)[3]) * 1000.0 for p in sample_vs if sec_bvh.find_nearest(p)[0] is not None), default=999.0)
                if sec_min > 8.0:
                    defects.append({
                        "zone": "HOST",
                        "severity": "P0",
                        "partName": o.name,
                        "hostName": sec_name,
                        "interfaceType": "bridged_rib",
                        "measurementMm": {"gapToSecondaryHostMm": round(sec_min, 1)},
                        "defect": f"3D接口实测：桥接部件 {o.name} 未贴合第二宿主 {sec_name}（最小间隙 {sec_min:.1f}mm）。",
                        "geometryFix": f"同时检查并贴合 {host_label} 与 {sec_name}。",
                    })

        if min_d > 10.0:
            defects.append({
                "zone": "3D_INTERFACE",
                "severity": "P0",
                "partName": o.name,
                "hostName": host_label,
                "interfaceType": iface,
                "measurementMm": {"minDistMm": min_d, "maxProudMm": max_out},
                "defect": f"3D接口实测：零件 {o.name} 完全脱离宿主 {host_label} 悬空（最小间隙 {min_d:.1f}mm）。",
                "geometryFix": f"将 {o.name} 通过宿主曲面贴合原语重新落座到 {host_label} 表面（间隙 <= 2mm）。",
            })
        elif iface == "surface_panel" and (max_out > max(42.0, max_proud * 1.45) or float_pct > 20.0):
            defects.append({
                "zone": "3D_INTERFACE",
                "severity": "P0",
                "partName": o.name,
                "hostName": host_label,
                "interfaceType": iface,
                "measurementMm": {"medianProudMm": med_out, "p95ProudMm": p95_out, "maxProudMm": max_out, "overThresholdPct": float_pct},
                "defect": f"3D接口实测：覆板/嵌片 {o.name} 相对宿主 {host_label} 外凸过高（最大 {max_out:.1f}mm，P95 {p95_out:.1f}mm，{float_pct:.1f}% 顶点超限），存在端面外露或翘边。",
                "geometryFix": f"将 {o.name} 顶点投射贴合至 {host_label} 曲面，检查法向距离。",
            })
        # A mount may stand out from its host by design, so only a limit the part itself declares is checked.
        elif iface == "host_mount" and "as_max_proud_mm" in o and (p95_out > max_proud or max_out > max(85.0, max_proud * 1.45)):
            defects.append({
                "zone": "HOST",
                "severity": "P0",
                "partName": o.name,
                "hostName": host_label,
                "interfaceType": iface,
                "measurementMm": {"minDistMm": min_d, "p95ProudMm": p95_out, "maxProudMm": max_out},
                "defect": f"3D接口实测：表面槽件/百叶 {o.name} 下沿或端头突出曲面船体 {max_out:.1f}mm（P95 {p95_out:.1f}mm），形成悬空方块穿帮。",
                "geometryFix": f"将 {o.name} 按宿主 {host_label} 局部曲面法线与曲率贴合内嵌。",
            })

    # 4. Winding / Inverted-Normal & Double-Sided Masking Audit
    def _is_cutout_mask_material(mat) -> bool:
        if mat is None:
            return False
        if str(getattr(mat, "blend_method", "")).upper() == "CLIP":
            return True
        if str(mat.get("alphaMode") or "").upper() == "MASK":
            return True
        return False

    for o in meshes:
        oe = o.evaluated_get(depsgraph)
        me = oe.to_mesh()
        try:
            if not me or len(me.polygons) < 4:
                continue
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.faces.ensure_lookup_table()
            is_closed = all(len(e.link_faces) == 2 for e in bm.edges) if len(bm.edges) > 0 else False
            signed_vol = float(bm.calc_volume(signed=True)) if is_closed else 0.0
            bm.free()
            has_double_sided = any(
                (m is not None and not bool(getattr(m, "use_backface_culling", False)) and not _is_cutout_mask_material(m))
                for m in (o.data.materials or [])
            )
            if is_closed and signed_vol < -1e-5:
                defects.append({
                    "zone": "3D_INTERFACE",
                    "severity": "P0",
                    "partName": o.name,
                    "hostName": o.name,
                    "interfaceType": "winding_check",
                    "measurementMm": {"signedVolume": round(signed_vol, 5), "maskedByDoubleSided": has_double_sided},
                    "defect": f"3D法线实测：封闭零件 {o.name} 存在整体翻转法线（有符号体积 {signed_vol:.5f}）" + ("，且被 doubleSided 材质掩盖！" if has_double_sided else "。"),
                    "geometryFix": f"对 {o.name} 执行 bmesh.ops.recalc_face_normals 并开启单面背面剔除验证。",
                })
        finally:
            oe.to_mesh_clear()

    # 5. Near-Coplanar Overlap / Z-Fighting Audit across primary structural hull shells!
    # Catches overlapping inner gunwale walls / duplicated hull strips (e.g. HostFit_V3 port S-curve streaks!).
    if len(primary_shells) >= 2:
        shell_tri_data: list[tuple[bpy.types.Object, Any, list[Vector], list[Vector], list[float]]] = []
        from mathutils.bvhtree import BVHTree

        for o in primary_shells[:8]:
            oe = o.evaluated_get(depsgraph)
            me = oe.to_mesh()
            try:
                if not me or len(me.vertices) < 3:
                    continue
                me.calc_loop_triangles()
                if not me.loop_triangles:
                    continue
                mw = oe.matrix_world
                nm = mw.to_3x3().inverted_safe().transposed()
                w_vs = [mw @ v.co for v in me.vertices]
                tris: list[tuple[int, int, int]] = []
                ctrs: list[Vector] = []
                nrms: list[Vector] = []
                areas: list[float] = []
                for lt in me.loop_triangles:
                    i0, i1, i2 = lt.vertices[0], lt.vertices[1], lt.vertices[2]
                    v0, v1, v2 = w_vs[i0], w_vs[i1], w_vs[i2]
                    cr = (v1 - v0).cross(v2 - v0)
                    ar = 0.5 * cr.length
                    if ar < 1e-7:
                        continue
                    tris.append((i0, i1, i2))
                    ctrs.append((v0 + v1 + v2) / 3.0)
                    nrms.append(cr.normalized())
                    areas.append(ar)
                if tris:
                    bvh_s = BVHTree.FromPolygons(w_vs, tris, all_triangles=True, epsilon=0.004)
                    shell_tri_data.append((o, bvh_s, ctrs, nrms, areas))
            finally:
                oe.to_mesh_clear()

        for ai in range(len(shell_tri_data)):
            oa, bvha, ctrs_a, nrms_a, areas_a = shell_tri_data[ai]
            for bi in range(ai + 1, len(shell_tri_data)):
                ob, bvhb, ctrs_b, nrms_b, areas_b = shell_tri_data[bi]
                # Query near-coplanar faces within 4.5mm (catches BOTH exact-touching AND 1..4mm WebGL Z-fighting!)
                n_a = len(ctrs_a)
                stride = max(1, n_a // 360)
                coplanar_hits = 0
                coplanar_area_m2 = 0.0
                for ia_t in range(0, n_a, stride):
                    loc, nb, ib_t, dist = bvhb.find_nearest(ctrs_a[ia_t], 0.0045)
                    if loc is None or nb is None:
                        continue
                    na = nrms_a[ia_t]
                    if abs(na.dot(nb)) < 0.965:
                        continue
                    coplanar_hits += 1
                    coplanar_area_m2 += areas_a[ia_t] * stride
                if coplanar_hits >= 4:
                    est_cm2 = round(coplanar_area_m2 * 10000.0, 1)
                    if est_cm2 >= 35.0:
                        measurements.append({
                            "partName": oa.name,
                            "hostName": ob.name,
                            "interfaceType": "coplanar_zfighting",
                            "overlapAreaCm2": est_cm2,
                            "coplanarTriHits": coplanar_hits,
                        })
                        defects.append({
                            "zone": "3D_INTERFACE",
                            "severity": "P0",
                            "partName": oa.name,
                            "hostName": ob.name,
                            "interfaceType": "coplanar_zfighting",
                            "measurementMm": {"overlapAreaCm2": est_cm2, "coplanarTriHits": coplanar_hits},
                            "defect": f"3D共面重叠实测：{oa.name} 与 {ob.name} 存在约 {est_cm2:.1f} cm² 近共面重叠（<4.5mm），实时 WebGL 会出现锯齿状 Z-fighting 条纹。",
                            "geometryFix": f"修剪 {oa.name} 与 {ob.name} 的重叠站位区间，或改用单一连续内壁壳体并将次壳内壁退让 >= 15mm。",
                        })

    # 6. Self-Folded / Accordion Ribbon & Non-Manifold Pinch Audit (catches folded bow/panel skins BEFORE Cycles AO bakes black tears!)
    for o in meshes:
        if len(o.data.polygons) < 12:
            continue
        oe = o.evaluated_get(depsgraph)
        me = oe.to_mesh()
        try:
            if not me or len(me.polygons) < 12:
                continue
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.normal_update()
            folded_edges = 0
            checked_edges = 0
            for e in bm.edges:
                if len(e.link_faces) != 2:
                    continue
                f0, f1 = e.link_faces[0], e.link_faces[1]
                if f0.calc_area() < 1e-5 or f1.calc_area() < 1e-5:
                    continue
                checked_edges += 1
                # Two adjacent faces on the same manifold edge pointing nearly opposite (< -0.82 -> >145 deg fold-back!)
                # Exclude legitimate ultra-thin 2-sided fin edges by requiring both faces have non-trivial width
                if f0.normal.dot(f1.normal) < -0.82:
                    folded_edges += 1
            bm.free()
            iface_o = str(o.get("as_interface_type") or "")
            fold_pct = round(100.0 * folded_edges / max(1, checked_edges), 2)
            # Flag folded ribbon artifacts (stricter on surface_panel parts, safe threshold on general hard-surface meshes)
            is_folded = (folded_edges >= 6 and fold_pct >= 3.0) if iface_o == "surface_panel" else (folded_edges >= 14 and fold_pct >= 6.0)
            if is_folded:
                measurements.append({
                    "partName": o.name,
                    "interfaceType": "self_fold_artifact",
                    "foldedEdges": folded_edges,
                    "checkedEdges": checked_edges,
                    "foldedPct": fold_pct,
                })
                defects.append({
                    "zone": "3D_INTERFACE",
                    "severity": "P0",
                    "partName": o.name,
                    "hostName": str(o.get("as_host_name") or o.name),
                    "interfaceType": "self_fold_artifact",
                    "measurementMm": {"foldedEdges": folded_edges, "foldedPct": fold_pct},
                    "defect": f"3D自折叠实测：{o.name} 存在 {folded_edges} 条严重反折边（{fold_pct:.1f}%），Cycles AO 烘焙将产生黑色撕裂三角。",
                    "geometryFix": f"修复 {o.name} 放样截面排序避免环面回折，或直接将该特征融合进主船体单流形网格。",
                })
        finally:
            oe.to_mesh_clear()

    return {
        "ok": True,
        "checkedParts": len(meshes),
        "defectCount": len(defects),
        "p0Count": sum(1 for d in defects if d.get("severity") == "P0"),
        "defects": defects,
        "measurements": measurements[:40],
    }


def _run_user_script(script_path_str: str | None):
    if not script_path_str:
        return
    import builtins

    kit_dir = str(Path(__file__).resolve().parent)
    if kit_dir not in sys.path:
        sys.path.insert(0, kit_dir)
    sp = Path(script_path_str).resolve()
    if not sp.is_file():
        raise FileNotFoundError(f"Script not found: {sp}")
    # Expose rectified canonical curves, quad topology kit & fairing optimizer to every Pure-Blender build script!
    ss_req = REQ.get("silhouette_snap_spec") or {}
    env_req = ss_req.get("envelopes") if isinstance(ss_req.get("envelopes"), dict) else (REQ.get("blueprint_envelopes") or ss_req)
    if isinstance(env_req, dict) and env_req:
        setattr(builtins, "ASSETSTUDIO_BLUEPRINT_ENVELOPES", env_req)
    try:
        import assetstudio_quad_kit as _qk
        import assetstudio_topo_optimizer as _to
        import assetstudio_topo_audit as _ta
        setattr(builtins, "assetstudio_quad_kit", _qk)
        setattr(builtins, "assetstudio_topo_optimizer", _to)
        setattr(builtins, "assetstudio_topo_audit", _ta)
    except Exception:
        pass
    curves_req = REQ.get("blueprint_curves")
    if isinstance(curves_req, dict) and curves_req:
        setattr(builtins, "ASSETSTUDIO_BLUEPRINT_CURVES", curves_req)
    sys.argv = [str(sp)]
    runpy.run_path(str(sp), run_name="__main__")
    # Ensure Blender returns to OBJECT mode if user script left any mesh in EDIT/SCULPT mode
    try:
        if bpy.context.active_object is not None and bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass
    bpy.context.view_layer.update()


# An imported base is normalized to a working size so alignment and rendering behave the same for every model;
# this scene property is the factor that turns the working size back into the asset's own size on export.
EXPORT_SCALE_KEY = "assetstudio_export_scale"


class _AtExportScale:
    """Scale the exported objects' root parents about the origin for the duration of an export, then restore them."""

    def __init__(self, objs):
        self.scale = float(bpy.context.scene.get(EXPORT_SCALE_KEY, 1.0) or 1.0)
        roots = []
        for o in objs:
            while o.parent is not None:
                o = o.parent
            if o not in roots:
                roots.append(o)
        self.roots = roots
        self.saved = []

    def __enter__(self):
        if abs(self.scale - 1.0) > 1e-6:
            sm = Matrix.Diagonal((self.scale, self.scale, self.scale, 1.0))
            self.saved = [(r, r.matrix_world.copy()) for r in self.roots]
            for r in self.roots:
                r.matrix_world = sm @ r.matrix_world
            bpy.context.view_layer.update()
        return self

    def __exit__(self, *exc):
        for r, mw in self.saved:
            r.matrix_world = mw
        if self.saved:
            bpy.context.view_layer.update()
        return False


def _export_fast_preview_glb(out_glb: Path):
    """Fast ~0.5s unbaked GLB export for live WebGL viewport preview during sculpting."""
    meshes = _scene_mesh_objects()
    if not meshes:
        return
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    with _AtExportScale(meshes):
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_apply=True,
            export_normals=True,
            export_materials="EXPORT",
        )


def _is_opaque_pbr_mat(mat: bpy.types.Material | None) -> bool:
    if not mat or not mat.use_nodes or not mat.node_tree:
        return False
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return False
    em_str = float(bsdf.inputs["Emission Strength"].default_value) if "Emission Strength" in bsdf.inputs else 0.0
    if em_str >= 1.2:
        return False
    trans = float(bsdf.inputs["Transmission Weight"].default_value) if "Transmission Weight" in bsdf.inputs else 0.0
    alpha = float(bsdf.inputs["Alpha"].default_value) if "Alpha" in bsdf.inputs else 1.0
    if trans > 0.35 or alpha < 0.85:
        return False
    return True


def _do_bake_export(out_glb: Path, tiles_dir: Path) -> dict:
    """Bake the atlas and export a GLB with optional per-part pivots and a four-view audit."""
    scene = bpy.context.scene
    _cleanup_studio_rig(scene)
    raw_meshes = _scene_mesh_objects()
    if not raw_meshes:
        raise RuntimeError("Session has 0 mesh objects to export")

    bake_ao = bool(REQ.get("bake_ao", True))
    bake_pbr = bool(REQ.get("bake_pbr", True))
    ao_res = max(512, min(4096, int(REQ.get("ao_resolution", 2048))))
    ao_samples = max(12, min(128, int(REQ.get("ao_samples", 32))))
    ao_strength = max(0.0, min(0.55, float(REQ.get("ao_strength", 0.0))))
    preserve_world = bool(REQ.get("preserve_world_coords", True))
    preserve_parts = bool(REQ.get("preserve_parts", False))

    # 1. Apply modifiers, normalize scale/rot, guarantee outward normals
    bpy.ops.object.select_all(action="DESELECT")
    flipped_fixed = 0
    for obj in raw_meshes:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for mod in list(obj.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception:
                pass
        if not preserve_parts:
            try:
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
            except Exception:
                pass
        try:
            me = obj.data
            bm = bmesh.new()
            bm.from_mesh(me)
            if bm.faces:
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bm.normal_update()
                # Only flip truly closed manifold volumes whose signed volume is negative (NEVER flip open-top decks/concave shells!)
                is_closed = all(e.is_manifold and len(e.link_faces) == 2 for e in bm.edges)
                if is_closed and bm.calc_volume(signed=True) < -1e-5:
                    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
                    flipped_fixed += 1
                # Hard-surface Smooth-by-Angle (38 deg): keep curved hulls smooth & 90-deg ribs/decks/seams razor sharp!
                sharp_rad = math.radians(38.0)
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
        except Exception:
            pass
        obj.select_set(False)

    bpy.context.view_layer.update()
    mn, mx = _world_bounds(raw_meshes)
    if not preserve_world:
        shift = Vector((-0.5 * (mn.x + mx.x), -0.5 * (mn.y + mx.y), -mn.z))
        roots = set()
        for obj in raw_meshes:
            if preserve_parts:
                while obj.parent is not None:
                    obj = obj.parent
            if obj.parent is None:
                roots.add(obj)
        for obj in roots:
            obj.location += shift
        bpy.context.view_layer.update()

    # 2. Keep named parts separate on request, including parts that share a material.
    groups: dict[str, list[bpy.types.Object]] = {}
    for obj in raw_meshes:
        mname = obj.data.materials[0].name if (obj.data.materials and obj.data.materials[0]) else "__default__"
        groups.setdefault(obj.name if preserve_parts else mname, []).append(obj)
    mesh_objs: list[bpy.types.Object] = []
    for mname, objs in groups.items():
        if len(objs) == 1:
            mesh_objs.append(objs[0])
            continue
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        try:
            bpy.ops.object.join()
            joined = bpy.context.active_object
            joined.name = f"Part_{mname}"
            mesh_objs.append(joined)
        except Exception:
            mesh_objs.extend(objs)

    # Triangulate BEFORE normal/AO baking so MikkTSpace tangents in WebGL match baked normals 100%!
    total_tris = 0
    for obj in mesh_objs:
        me = obj.data
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mod = obj.modifiers.new("TriangulateBeforeBake", "TRIANGULATE")
        mod.keep_custom_normals = True
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            pass
        obj.select_set(False)
        me.update()
        total_tris += len(me.polygons)

    # 3. Full Cycles PBR + AO Baking
    ao_baked = pbr_baked = normal_baked = False
    ao_error = None
    bake_quality_audit: dict = {"checked": False}
    baked_maps: list[str] = []
    baked_mat_count = 0
    if bake_ao or bake_pbr:
        try:
            opaque_objs = [o for o in mesh_objs if any(_is_opaque_pbr_mat(m) for m in o.data.materials)]
            opaque_mats = []
            seen = set()
            for o in opaque_objs:
                for m in o.data.materials:
                    if _is_opaque_pbr_mat(m) and m.as_pointer() not in seen:
                        seen.add(m.as_pointer())
                        opaque_mats.append(m)
            if opaque_objs and opaque_mats:
                # Preserve existing clean native UV on single-mesh AI assets (Tripo/Meshy) instead of shattering into 66-deg fragments!
                preserve_native_uv = (
                    len(opaque_objs) == 1
                    and len(opaque_objs[0].data.uv_layers) > 0
                    and len(opaque_objs[0].data.polygons) > 500
                    and any(
                        n.type == "TEX_IMAGE" and n.image is not None and not n.name.startswith("__TVP_")
                        for m in opaque_mats
                        for n in (m.node_tree.nodes if m.use_nodes and m.node_tree else [])
                    )
                )
                if preserve_native_uv:
                    me0 = opaque_objs[0].data
                    target_uv_name = me0.uv_layers.active.name if me0.uv_layers.active else me0.uv_layers[0].name
                    me0.uv_layers[target_uv_name].active = True
                    me0.uv_layers[target_uv_name].active_render = True
                else:
                    target_uv_name = "AO_UV"
                    bpy.ops.object.select_all(action="DESELECT")
                    for obj in opaque_objs:
                        me = obj.data
                        if "UVMap" in me.uv_layers:
                            me.uv_layers["UVMap"].active_render = True
                        if "AO_UV" not in me.uv_layers:
                            me.uv_layers.new(name="AO_UV")
                        me.uv_layers.active = me.uv_layers["AO_UV"]
                        obj.select_set(True)
                    bpy.context.view_layer.objects.active = opaque_objs[0]
                    bpy.ops.object.mode_set(mode="EDIT")
                    bpy.ops.mesh.select_all(action="SELECT")
                    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.016)
                    bpy.ops.object.mode_set(mode="OBJECT")

                scene.render.engine = "CYCLES"
                # Prefer GPU (OPTIX -> CUDA) with OpenImageDenoise when available, graceful CPU fallback!
                _gpu_ok = False
                try:
                    cprefs = bpy.context.preferences.addons["cycles"].preferences
                    for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
                        try:
                            cprefs.compute_device_type = backend
                            # get_devices() probes every backend on each call; one backend at a time stays quick.
                            devices = cprefs.get_devices_for_type(backend)
                            if any(d.type == backend for d in devices):
                                for d in devices:
                                    d.use = (d.type == backend)
                                scene.cycles.device = "GPU"
                                _gpu_ok = True
                                break
                        except Exception:
                            continue
                except Exception:
                    pass
                if not _gpu_ok:
                    scene.cycles.device = "CPU"
                try:
                    scene.cycles.use_denoising = True
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                except Exception:
                    pass
                # Strict margin <= 25% of island_margin gap so dark crevice islands NEVER bleed black specks onto metal!
                scene.render.bake.margin = max(4, min(10, int(round(ao_res * 0.0035))))
                if hasattr(scene.render.bake, "margin_type"):
                    scene.render.bake.margin_type = "EXTEND"
                scene.render.bake.use_clear = True
                if not scene.world:
                    scene.world = bpy.data.worlds.new("BakeWorld")
                if hasattr(scene.world, "light_settings"):
                    scene.world.light_settings.distance = 0.35

                mat_snaps = []
                any_norm = any_metal = False
                for mat in opaque_mats:
                    nt = mat.node_tree
                    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    mat_out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                    if not bsdf or not mat_out:
                        continue
                    bn = nt.nodes.new("ShaderNodeTexImage")
                    bn.name = "__TEMP_PBR_BAKE__"
                    b_in, r_in, m_in, n_in = bsdf.inputs["Base Color"], bsdf.inputs["Roughness"], bsdf.inputs["Metallic"], bsdf.inputs["Normal"]
                    if n_in.is_linked:
                        any_norm = True
                    if m_in.is_linked:
                        any_metal = True
                    mat_snaps.append({
                        "mat": mat, "nt": nt, "bsdf": bsdf, "mat_out": mat_out, "bn": bn,
                        "base_sock": b_in.links[0].from_socket if b_in.is_linked else None,
                        "base_val": tuple(b_in.default_value),
                        "rough_sock": r_in.links[0].from_socket if r_in.is_linked else None,
                        "rough_val": float(r_in.default_value),
                        "metal_sock": m_in.links[0].from_socket if m_in.is_linked else None,
                        "metal_val": float(m_in.default_value),
                        "norm_linked": bool(n_in.is_linked),
                    })

                def _sel(img):
                    for s in mat_snaps:
                        s["bn"].image = img
                        for n in s["nt"].nodes:
                            n.select = False
                        s["bn"].select = True
                        s["nt"].nodes.active = s["bn"]
                    bpy.ops.object.select_all(action="DESELECT")
                    for o in opaque_objs:
                        o.select_set(True)
                    bpy.context.view_layer.objects.active = opaque_objs[0]

                ao_img = norm_img = bc_img = r_img = m_img = None
                if bake_ao:
                    ao_img = bpy.data.images.new("BakedAO", width=ao_res, height=ao_res, alpha=False, is_data=True)
                    ao_img.colorspace_settings.name = "Non-Color"
                    scene.cycles.samples = ao_samples
                    _sel(ao_img)
                    bpy.ops.object.bake(type="AO")
                    ao_img.pack()
                    ao_baked = True
                    baked_maps.append("BakedAO")
                    # Post-Bake AO Black-Artifact Gate (<0.15s): scan real UV-covered faces for black AO tear clusters!
                    try:
                        import numpy as np

                        w_ao, h_ao = ao_img.size[0], ao_img.size[1]
                        if w_ao >= 64 and h_ao >= 64:
                            px_ao = np.empty(w_ao * h_ao * 4, dtype=np.float32)
                            ao_img.pixels.foreach_get(px_ao)
                            ao_lum = px_ao.reshape((h_ao, w_ao, 4))[:, :, 0]
                            # Sample exact UV triangle centroids of EXTERIOR opaque faces (skip buried internal cavities!)
                            # An exterior face's outward point `center + normal * 0.025` is NOT immediately occluded by another solid!
                            deps_ao = bpy.context.evaluated_depsgraph_get()
                            all_bvh_ao = _build_world_bvh_for_objects(opaque_objs, deps_ao)
                            us_s: list[float] = []
                            vs_s: list[float] = []
                            for o_a in opaque_objs:
                                me_a = o_a.data
                                uv_l = me_a.uv_layers.get(target_uv_name) or me_a.uv_layers.active
                                if not uv_l:
                                    continue
                                uv_d = uv_l.data
                                mw_a = o_a.matrix_world
                                nm_a = mw_a.to_3x3().inverted_safe().transposed()
                                stride_p = max(1, len(me_a.polygons) // 2500)
                                for pi_a in range(0, len(me_a.polygons), stride_p):
                                    poly_a = me_a.polygons[pi_a]
                                    if poly_a.loop_total < 3 or poly_a.area < 1e-5:
                                        continue
                                    # Skip hidden interior faces immediately blocked within 18mm along their outward normal
                                    if all_bvh_ao is not None:
                                        wc = mw_a @ poly_a.center
                                        wn = (nm_a @ poly_a.normal).normalized()
                                        hit_l, _hn, _hi, _hd = all_bvh_ao.ray_cast(wc + wn * 0.002, wn, 0.022)
                                        if hit_l is not None:
                                            continue
                                    u_c = sum(uv_d[li].uv[0] for li in poly_a.loop_indices) / poly_a.loop_total
                                    v_c = sum(uv_d[li].uv[1] for li in poly_a.loop_indices) / poly_a.loop_total
                                    us_s.append(u_c)
                                    vs_s.append(v_c)
                            if us_s:
                                u_idx = np.clip((np.array(us_s) * (w_ao - 1)).astype(np.int32), 0, w_ao - 1)
                                v_idx = np.clip((np.array(vs_s) * (h_ao - 1)).astype(np.int32), 0, h_ao - 1)
                                face_ao = ao_lum[v_idx, u_idx]
                                pure_black_pct = round(float((face_ao < 0.05).mean()) * 100.0, 2)
                                severe_dark_pct = round(float((face_ao < 0.14).mean()) * 100.0, 2)
                                med_ao = round(float(np.median(face_ao)), 3)
                                bake_quality_audit = {
                                    "checked": True,
                                    "sampledFaces": len(us_s),
                                    "medianFaceAO": med_ao,
                                    "pureBlackAoPct": pure_black_pct,
                                    "severeDarkAoPct": severe_dark_pct,
                                    "gpuUsed": bool(_gpu_ok),
                                    "denoised": True,
                                    "aoResolution": ao_res,
                                    "passed": pure_black_pct <= 4.5,
                                }
                    except Exception:
                        pass

                t_nodes: dict[int, list] = {id(s["mat"]): [] for s in mat_snaps}
                if bake_pbr:
                    if any_norm and not preserve_native_uv:
                        norm_img = bpy.data.images.new("BakedNormal", width=ao_res, height=ao_res, alpha=False, is_data=True)
                        norm_img.colorspace_settings.name = "Non-Color"
                        scene.cycles.samples = 1
                        scene.render.bake.normal_space = "TANGENT"
                        _sel(norm_img)
                        bpy.ops.object.bake(type="NORMAL")
                        norm_img.pack()
                        normal_baked = True
                        baked_maps.append("BakedNormal")
                    elif any_norm and preserve_native_uv:
                        # Keep Tripo/AI-GLB's original lossless 4K tangent-space Normal Map directly (zero re-bake degradation!)
                        normal_baked = True
                        baked_maps.append("NativeNormalPreserved")

                    bc_img = bpy.data.images.new("BakedBaseColor", width=ao_res, height=ao_res, alpha=False, is_data=False)
                    bc_img.colorspace_settings.name = "sRGB"
                    for s in mat_snaps:
                        nt = s["nt"]
                        em = nt.nodes.new("ShaderNodeEmission")
                        em.inputs["Strength"].default_value = 1.0
                        s["em"] = em
                        t_nodes[id(s["mat"])].append(em)
                        if ao_img is not None and ao_strength > 0.001:
                            uv_n = nt.nodes.new("ShaderNodeUVMap"); uv_n.uv_map = target_uv_name
                            ao_t = nt.nodes.new("ShaderNodeTexImage"); ao_t.image = ao_img
                            mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"
                            mx.inputs["Factor"].default_value = ao_strength
                            nt.links.new(uv_n.outputs["UV"], ao_t.inputs["Vector"])
                            if s["base_sock"]: nt.links.new(s["base_sock"], mx.inputs[6])
                            else: mx.inputs[6].default_value = s["base_val"]
                            nt.links.new(ao_t.outputs["Color"], mx.inputs[7])
                            nt.links.new(mx.outputs[2], em.inputs["Color"])
                            t_nodes[id(s["mat"])].extend([uv_n, ao_t, mx])
                        else:
                            if s["base_sock"]: nt.links.new(s["base_sock"], em.inputs["Color"])
                            else: em.inputs["Color"].default_value = s["base_val"]
                        s_in = s["mat_out"].inputs["Surface"]
                        for lnk in list(s_in.links): nt.links.remove(lnk)
                        nt.links.new(em.outputs["Emission"], s_in)
                    scene.cycles.samples = 1
                    _sel(bc_img)
                    bpy.ops.object.bake(type="EMIT")
                    bc_img.pack()
                    baked_maps.append("BakedBaseColor")

                    r_img = bpy.data.images.new("BakedRoughness", width=ao_res, height=ao_res, alpha=False, is_data=True)
                    r_img.colorspace_settings.name = "Non-Color"
                    for s in mat_snaps:
                        nt = s["nt"]; em = s["em"]
                        for lnk in list(em.inputs["Color"].links): nt.links.remove(lnk)
                        if s["rough_sock"]: nt.links.new(s["rough_sock"], em.inputs["Color"])
                        else:
                            rv = s["rough_val"]
                            em.inputs["Color"].default_value = (rv, rv, rv, 1.0)
                    scene.cycles.samples = 1
                    _sel(r_img)
                    bpy.ops.object.bake(type="EMIT")
                    r_img.pack()
                    baked_maps.append("BakedRoughness")

                    if any_metal:
                        m_img = bpy.data.images.new("BakedMetallic", width=ao_res, height=ao_res, alpha=False, is_data=True)
                        m_img.colorspace_settings.name = "Non-Color"
                        for s in mat_snaps:
                            nt = s["nt"]; em = s["em"]
                            for lnk in list(em.inputs["Color"].links): nt.links.remove(lnk)
                            if s["metal_sock"]: nt.links.new(s["metal_sock"], em.inputs["Color"])
                            else:
                                mv = s["metal_val"]
                                em.inputs["Color"].default_value = (mv, mv, mv, 1.0)
                        scene.cycles.samples = 1
                        _sel(m_img)
                        bpy.ops.object.bake(type="EMIT")
                        m_img.pack()
                        baked_maps.append("BakedMetallic")
                    pbr_baked = True

                gltf_grp = bpy.data.node_groups.get("glTF Material Output")
                if ao_img is not None and gltf_grp is None:
                    gltf_grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
                    gltf_grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")

                for s in mat_snaps:
                    nt = s["nt"]; bsdf = s["bsdf"]; mat_out = s["mat_out"]
                    if s["bn"].name in nt.nodes: nt.nodes.remove(s["bn"])
                    for tn in t_nodes.get(id(s["mat"]), []):
                        if tn.name in nt.nodes: nt.nodes.remove(tn)
                    s_in = mat_out.inputs["Surface"]
                    for lnk in list(s_in.links): nt.links.remove(lnk)
                    nt.links.new(bsdf.outputs["BSDF"], s_in)

                    uv_n = nt.nodes.new("ShaderNodeUVMap"); uv_n.uv_map = target_uv_name
                    if bc_img:
                        for lnk in list(bsdf.inputs["Base Color"].links): nt.links.remove(lnk)
                        t = nt.nodes.new("ShaderNodeTexImage"); t.image = bc_img
                        nt.links.new(uv_n.outputs["UV"], t.inputs["Vector"])
                        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
                    if r_img:
                        for lnk in list(bsdf.inputs["Roughness"].links): nt.links.remove(lnk)
                        t = nt.nodes.new("ShaderNodeTexImage"); t.image = r_img
                        nt.links.new(uv_n.outputs["UV"], t.inputs["Vector"])
                        nt.links.new(t.outputs["Color"], bsdf.inputs["Roughness"])
                    if m_img:
                        for lnk in list(bsdf.inputs["Metallic"].links): nt.links.remove(lnk)
                        t = nt.nodes.new("ShaderNodeTexImage"); t.image = m_img
                        nt.links.new(uv_n.outputs["UV"], t.inputs["Vector"])
                        nt.links.new(t.outputs["Color"], bsdf.inputs["Metallic"])
                    if norm_img and s["norm_linked"]:
                        for lnk in list(bsdf.inputs["Normal"].links): nt.links.remove(lnk)
                        t = nt.nodes.new("ShaderNodeTexImage"); t.image = norm_img
                        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.space = "TANGENT"; nm.uv_map = target_uv_name; nm.inputs["Strength"].default_value = 1.0
                        nt.links.new(uv_n.outputs["UV"], t.inputs["Vector"])
                        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
                        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
                    if ao_img and gltf_grp and "Occlusion" in gltf_grp.interface.items_tree:
                        t = nt.nodes.new("ShaderNodeTexImage"); t.image = ao_img
                        nt.links.new(uv_n.outputs["UV"], t.inputs["Vector"])
                        og = nt.nodes.new("ShaderNodeGroup"); og.node_tree = gltf_grp
                        if "Occlusion" in og.inputs:
                            nt.links.new(t.outputs["Color"], og.inputs["Occlusion"])
                    s["mat"].use_backface_culling = False
                    baked_mat_count += 1

                for o in opaque_objs:
                    if target_uv_name in o.data.uv_layers:
                        o.data.uv_layers.active = o.data.uv_layers[target_uv_name]
                        o.data.uv_layers[target_uv_name].active_render = True
        except Exception as exc:
            ao_error = str(exc)
            # CRITICAL: Always restore Principled BSDF -> Material Output & clean temp Emission bake nodes on failure!
            for s in mat_snaps:
                nt = s["nt"]
                if s.get("bn") and s["bn"].name in nt.nodes:
                    nt.nodes.remove(s["bn"])
                for tn in t_nodes.get(id(s["mat"]), []):
                    if tn.name in nt.nodes:
                        nt.nodes.remove(tn)
                s_in = s["mat_out"].inputs["Surface"]
                for lnk in list(s_in.links):
                    nt.links.remove(lnk)
                nt.links.new(s["bsdf"].outputs["BSDF"], s_in)

    # 4. Export GLB (mesh is already triangulated BEFORE normal/AO baking so WebGL MikkTSpace tangents match 100%!)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
        if preserve_parts:
            parent = obj.parent
            while parent is not None:
                if parent.type == "EMPTY":
                    parent.select_set(True)
                parent = parent.parent
    with _AtExportScale(mesh_objs):
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_apply=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
        )

    # 5. Render uncompressed 4-view audit of the final baked GLB materials (respecting auto-detected cameraAngles!)
    rw = max(512, min(2048, int(REQ.get("render_width", 1024))))
    rh = max(512, min(2048, int(REQ.get("render_height", 768))))
    cam_ang = REQ.get("camera_angles") if isinstance(REQ.get("camera_angles"), dict) else {}
    iso_az = float(cam_ang.get("isoAzimuthDeg", 42.0))
    iso_el = float(cam_ang.get("isoElevationDeg", 28.0))
    iso_lens = float(cam_ang.get("isoLens", 45.0))
    iso_dist_mult = float(cam_ang.get("distanceMult", round(1.82 * (iso_lens / 45.0), 3)))
    front_el = float(cam_ang.get("frontElevationDeg", 0.0))
    tiles = {}
    if bool(REQ.get("render_4view", True)):
        shots_4 = [
            {"name": "iso", "target": "all", "azimuth_deg": iso_az, "elevation_deg": iso_el, "distance_mult": iso_dist_mult, "lens": iso_lens, "width": rw, "height": rh, "samples": 24},
            {"name": "top", "target": "all", "preset": "top", "width": rw, "height": rh, "samples": 24},
            {"name": "front", "target": "all", "preset": "front", "elevation_deg": front_el, "width": rw, "height": rh, "samples": 24},
            {"name": "side", "target": "all", "preset": "side", "width": rw, "height": rh, "samples": 24},
            # Off-axis 3D turntable close-ups expose pillowing, UV seams, and 2D-projection illusions immediately!
            {"name": "turn_bow34", "target": "all", "azimuth_deg": 32.0, "elevation_deg": 18.0, "distance_mult": 1.48, "lens": 52.0, "width": rw, "height": rh, "samples": 20},
            {"name": "turn_stern34", "target": "all", "azimuth_deg": 145.0, "elevation_deg": 24.0, "distance_mult": 1.55, "lens": 52.0, "width": rw, "height": rh, "samples": 20},
        ]
        tiles = _render_shots(shots_4, tiles_dir, default_samples=24)

    packed_images = [
        {"name": i.name, "width": i.size[0], "height": i.size[1]}
        for i in bpy.data.images
        if i.size[0] > 0 and not i.name.startswith("__TriViewProj_")
    ]
    return {
        "meshCount": len(mesh_objs),
        "preserveParts": preserve_parts,
        "partNames": [o.name for o in mesh_objs],
        "triangles": total_tris,
        "aoBaked": ao_baked,
        "pbrBaked": pbr_baked,
        "normalBaked": normal_baked,
        "bakedMaps": baked_maps,
        "flippedPartsFixed": flipped_fixed,
        "bakedMaterialCount": baked_mat_count,
        "aoError": ao_error,
        "bakeQualityAudit": bake_quality_audit,
        "embeddedImages": packed_images,
        "glbBytes": out_glb.stat().st_size if out_glb.is_file() else 0,
        "tiles": tiles,
    }


def _strip_native_pbr_calibration() -> int:
    """Idempotently unwrap any previously applied __AIPBR_* de-chrome & native BaseColor tone nodes."""
    unwrapped = 0
    for mat in list(bpy.data.materials):
        if not mat or not mat.use_nodes or not mat.node_tree:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            # 1. Restore Base Color (unwrap __AIPBR_Clamp -> __AIPBR_RgbMul -> __AIPBR_Sat chain)
            bc_clamp = nt.nodes.get("__AIPBR_Clamp")
            bc_sat = nt.nodes.get("__AIPBR_Sat")
            if bc_clamp is not None and bc_sat is not None:
                # Reconnect whatever downstream socket reads __AIPBR_Clamp (BSDF Base Color or __TVP_FinalMix.A)
                targets = [lk.to_socket for lk in list(nt.links) if lk.from_node == bc_clamp]
                src_links = list(bc_sat.inputs["Color"].links)
                src_val = tuple(bc_sat.inputs["Color"].default_value)
                for lk in list(nt.links):
                    if lk.from_node == bc_clamp:
                        nt.links.remove(lk)
                for ts in targets:
                    if src_links:
                        nt.links.new(src_links[0].from_socket, ts)
                    else:
                        ts.default_value = src_val
                unwrapped += 1
            # 2. Restore Metallic (linked or scalar)
            met_cap = nt.nodes.get("__AIPBR_MetCap")
            met_mul = nt.nodes.get("__AIPBR_MetMul")
            met_in = bsdf.inputs.get("Metallic")
            if met_in is not None:
                if met_cap is not None and met_mul is not None and any(lk.from_node == met_cap for lk in met_in.links):
                    for lk in list(met_in.links):
                        nt.links.remove(lk)
                    if met_mul.inputs[0].links:
                        nt.links.new(met_mul.inputs[0].links[0].from_socket, met_in)
                    else:
                        met_in.default_value = float(met_mul.inputs[0].default_value)
                elif "__aipbr_orig_metallic" in mat and not met_in.is_linked:
                    met_in.default_value = float(mat["__aipbr_orig_metallic"])
            if "__aipbr_orig_metallic" in mat:
                del mat["__aipbr_orig_metallic"]
            # 3. Restore Roughness (linked or scalar)
            rgh_flr = nt.nodes.get("__AIPBR_RoughFloor")
            rgh_in = bsdf.inputs.get("Roughness")
            if rgh_in is not None:
                if rgh_flr is not None and any(lk.from_node == rgh_flr for lk in rgh_in.links):
                    for lk in list(rgh_in.links):
                        nt.links.remove(lk)
                    if rgh_flr.inputs[0].links:
                        nt.links.new(rgh_flr.inputs[0].links[0].from_socket, rgh_in)
                    else:
                        rgh_in.default_value = float(rgh_flr.inputs[0].default_value)
                elif "__aipbr_orig_roughness" in mat and not rgh_in.is_linked:
                    rgh_in.default_value = float(mat["__aipbr_orig_roughness"])
            if "__aipbr_orig_roughness" in mat:
                del mat["__aipbr_orig_roughness"]
        for old_n in [n for n in nt.nodes if n.name.startswith("__AIPBR_")]:
            nt.nodes.remove(old_n)
    return unwrapped


def _apply_native_pbr_calibration(pbr_spec: dict | None) -> dict:
    """Generic Zero-LLM AI-GLB PBR De-Chroming + Native BaseColor Per-Channel RGB Tone Calibration!

    Prevents high-metallic / low-roughness AI-generated PBR maps (Tripo, Meshy) from
    crushing dark grey steel & colored accent stripes into black chrome under white studio lighting,
    AND calibrates native BaseColor luminance/RGB/saturation directly against the 4-view reference
    even when 4-view projection is skipped or restricted to missing views!
    """
    if not isinstance(pbr_spec, dict) or not bool(pbr_spec.get("enabled", True)):
        return {"applied": False}

    dechrome = bool(pbr_spec.get("dechrome", True))
    met_scale = max(0.0, min(1.0, float(pbr_spec.get("metallicScale", 0.36))))
    met_max = max(0.0, min(1.0, float(pbr_spec.get("metallicMax", 0.34))))
    rough_min = max(0.0, min(0.95, float(pbr_spec.get("roughnessMin", 0.42))))
    sat_boost = max(0.5, min(2.0, float(pbr_spec.get("saturationBoost", 1.12))))
    raw_rgb = pbr_spec.get("rgbGain")
    if isinstance(raw_rgb, (list, tuple)) and len(raw_rgb) == 3:
        rgb_gain = tuple(max(0.35, min(3.2, float(c))) for c in raw_rgb)
    else:
        g = max(0.35, min(3.2, float(pbr_spec.get("albedoGain", 1.0))))
        rgb_gain = (g, g, g)

    # Idempotently unwrap prior calibration before splicing fresh nodes
    _strip_native_pbr_calibration()

    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"applied": False}

    mats_seen = set()
    updated_mats = 0
    dechromed_linked_met = 0
    for o in meshes:
        for slot in o.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes or not mat.node_tree or mat.name in mats_seen:
                continue
            mats_seen.add(mat.name)
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            em_s = bsdf.inputs.get("Emission Strength")
            tr_s = bsdf.inputs.get("Transmission Weight")
            al_s = bsdf.inputs.get("Alpha")
            if (em_s and not em_s.is_linked and float(em_s.default_value) > 0.4) or (tr_s and not tr_s.is_linked and float(tr_s.default_value) > 0.25) or (al_s and not al_s.is_linked and float(al_s.default_value) < 0.85):
                continue

            if dechrome:
                # 1. Attenuate BOTH linked (glTF ORM texture!) and unlinked Metallic so studio renders never crush black!
                met_in = bsdf.inputs.get("Metallic")
                if met_in is not None:
                    if met_in.is_linked:
                        src_m = met_in.links[0].from_socket
                        nt.links.remove(met_in.links[0])
                        m_mul = nt.nodes.new("ShaderNodeMath")
                        m_mul.name = "__AIPBR_MetMul"
                        m_mul.operation = "MULTIPLY"
                        m_mul.use_clamp = True
                        nt.links.new(src_m, m_mul.inputs[0])
                        m_mul.inputs[1].default_value = met_scale
                        m_cap = nt.nodes.new("ShaderNodeMath")
                        m_cap.name = "__AIPBR_MetCap"
                        m_cap.operation = "MINIMUM"
                        m_cap.use_clamp = True
                        nt.links.new(m_mul.outputs[0], m_cap.inputs[0])
                        m_cap.inputs[1].default_value = met_max
                        nt.links.new(m_cap.outputs[0], met_in)
                        dechromed_linked_met += 1
                    else:
                        orig_m = float(met_in.default_value)
                        if orig_m > met_max:
                            mat["__aipbr_orig_metallic"] = orig_m
                            met_in.default_value = min(met_max, orig_m * met_scale)

                # 2. Lift Roughness floor (linked ORM or scalar) to avoid mirror black/white specular streaks
                rgh_in = bsdf.inputs.get("Roughness")
                if rgh_in is not None:
                    if rgh_in.is_linked:
                        src_r = rgh_in.links[0].from_socket
                        nt.links.remove(rgh_in.links[0])
                        r_flr = nt.nodes.new("ShaderNodeMath")
                        r_flr.name = "__AIPBR_RoughFloor"
                        r_flr.operation = "MAXIMUM"
                        r_flr.use_clamp = True
                        nt.links.new(src_r, r_flr.inputs[0])
                        r_flr.inputs[1].default_value = rough_min
                        nt.links.new(r_flr.outputs[0], rgh_in)
                    else:
                        orig_r = float(rgh_in.default_value)
                        if orig_r < rough_min:
                            mat["__aipbr_orig_roughness"] = orig_r
                            rgh_in.default_value = rough_min

            # 3. Native BaseColor Saturation + Per-Channel RGB Calibration (applied right before BSDF or __TVP_FinalMix.A!)
            need_tone = (abs(sat_boost - 1.0) > 1e-3) or any(abs(c - 1.0) > 1e-3 for c in rgb_gain)
            if need_tone:
                tvp_mix = nt.nodes.get("__TVP_FinalMix")
                target_sock = _mix_sock(tvp_mix.inputs, "A_Color", 6) if tvp_mix is not None else bsdf.inputs["Base Color"]
                orig_links = list(target_sock.links)
                orig_val = tuple(target_sock.default_value)
                sat_n = nt.nodes.new("ShaderNodeHueSaturation")
                sat_n.name = "__AIPBR_Sat"
                sat_n.inputs["Saturation"].default_value = sat_boost
                sat_n.inputs["Value"].default_value = 1.0
                if orig_links:
                    src_c = orig_links[0].from_socket
                    nt.links.remove(orig_links[0])
                    nt.links.new(src_c, sat_n.inputs["Color"])
                else:
                    sat_n.inputs["Color"].default_value = orig_val
                mul_n = nt.nodes.new("ShaderNodeVectorMath")
                mul_n.name = "__AIPBR_RgbMul"
                mul_n.operation = "MULTIPLY"
                nt.links.new(sat_n.outputs["Color"], mul_n.inputs[0])
                mul_n.inputs[1].default_value = rgb_gain
                cl_n = nt.nodes.new("ShaderNodeVectorMath")
                cl_n.name = "__AIPBR_Clamp"
                cl_n.operation = "MINIMUM"
                nt.links.new(mul_n.outputs["Vector"], cl_n.inputs[0])
                cl_n.inputs[1].default_value = (0.98, 0.98, 0.98)
                nt.links.new(cl_n.outputs["Vector"], target_sock)
            updated_mats += 1

    return {
        "applied": updated_mats > 0,
        "materialsUpdated": updated_mats,
        "dechromedLinkedMetallic": dechromed_linked_met,
        "dechrome": dechrome,
        "metallicScale": met_scale,
        "metallicMax": met_max,
        "roughnessMin": rough_min,
        "saturationBoost": sat_boost,
        "rgbGain": [round(c, 3) for c in rgb_gain],
    }


def _strip_triview_ref_projection() -> int:
    """Idempotently unwrap any previously applied __TVP_* Tri-View projection nodes back to each
    material's original procedural Base Color and purge stale __TriViewProj_* images."""
    unwrapped = 0
    for mat in list(bpy.data.materials):
        if not mat or not mat.use_nodes or not mat.node_tree:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        prev_mix = nt.nodes.get("__TVP_FinalMix")
        if bsdf is not None and prev_mix is not None:
            bc_in_prev = bsdf.inputs["Base Color"]
            # Only rewire Base Color if it is still driven by __TVP_FinalMix (never clobber manual user rewires!)
            if any(lk.from_node == prev_mix for lk in bc_in_prev.links):
                for lk in list(bc_in_prev.links):
                    nt.links.remove(lk)
                a_sock = _mix_sock(prev_mix.inputs, "A_Color", 6)
                if a_sock.links:
                    nt.links.new(a_sock.links[0].from_socket, bc_in_prev)
                else:
                    bc_in_prev.default_value = tuple(a_sock.default_value)
                unwrapped += 1
        for old_n in [n for n in nt.nodes if n.name.startswith("__TVP_")]:
            nt.nodes.remove(old_n)
    for old_im in [im for im in bpy.data.images if im.name.startswith("__TriViewProj_")]:
        bpy.data.images.remove(old_im, do_unlink=True)
    return unwrapped


def _apply_triview_ref_projection(proj_spec: dict | None) -> dict:
    """Apply 100% local, zero-LLM Normal-Weighted Tri-View Orthographic Texture Projection (TOP + SIDE + FRONT)
    directly onto every opaque non-emissive material in the scene using world-space Position & Normal nodes!
    - Bleed-padded RGBA maps with eroded alpha masks prevent ANY white studio background halo!
    - Smoothly falls back to each material's procedural PBR shader on underside/rear/occluded surfaces!
    - Packs images into scene.blend so bake_export bakes everything into a standard 2048px glTF BakedBaseColor!
    """
    if not isinstance(proj_spec, dict):
        return {"applied": False}
    maps = proj_spec.get("maps") or {}
    if not any(maps.get(k) and Path(maps[k]).is_file() for k in ("top", "side", "front", "iso")):
        return {"applied": False}
    blend_strength = float(proj_spec.get("blendStrength", 0.85))
    albedo_lift = max(0.35, min(2.5, float(proj_spec.get("albedoLift", 1.0))))

    def _lift_rgb(rgb_key: str, scalar_key: str, default_val: float) -> tuple[float, float, float]:
        raw_v = proj_spec.get(rgb_key)
        if isinstance(raw_v, (list, tuple)) and len(raw_v) == 3:
            return tuple(max(0.35, min(3.5, float(c) * albedo_lift)) for c in raw_v)
        sc = max(0.35, min(3.5, float(proj_spec.get(scalar_key, default_val)) * albedo_lift))
        return (sc, sc, sc)

    lift_top_rgb = _lift_rgb("liftTopRGB", "liftTop", 1.0)
    lift_side_rgb = _lift_rgb("liftSideRGB", "liftSide", 1.0)
    lift_front_rgb = _lift_rgb("liftFrontRGB", "liftFront", 1.0)
    lift_iso_rgb = _lift_rgb("liftIsoRGB", "liftIso", 1.0)
    raw_vw = proj_spec.get("viewWeights") if isinstance(proj_spec.get("viewWeights"), dict) else {}
    view_weights = {
        "top": max(0.0, min(1.0, float(raw_vw.get("top", 1.0)))),
        "side": max(0.0, min(1.0, float(raw_vw.get("side", 1.0)))),
        "front": max(0.0, min(1.0, float(raw_vw.get("front", 1.0)))),
        "iso": max(0.0, min(1.0, float(raw_vw.get("iso", 1.0)))),
    }
    iso_weight = max(0.0, min(1.0, float(proj_spec.get("isoWeight", 0.35)))) * view_weights["iso"]
    normal_power = max(2.0, min(14.0, float(proj_spec.get("normalPower", 5.5))))
    iso_cam_cfg = proj_spec.get("isoCamera") if isinstance(proj_spec.get("isoCamera"), dict) else None
    front_el_rad = math.radians(float(proj_spec.get("frontElevationDeg", 0.0)))

    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"applied": False}
    mn, mx = _world_bounds(meshes)
    sx = max(1e-4, mx.x - mn.x)
    sy = max(1e-4, mx.y - mn.y)
    sz = max(1e-4, mx.z - mn.z)
    cy_mid = 0.5 * (mn.y + mx.y)
    center_all = 0.5 * (mn + mx)
    span_all = max(sx, sy, sz, 0.35)

    # Precompute exact perspective ISO camera basis if ISO map & camera angles are available!
    iso_proj = None
    if maps.get("iso") and Path(maps["iso"]).is_file() and iso_weight > 1e-3 and iso_cam_cfg:
        iso_az_r = math.radians(float(iso_cam_cfg.get("isoAzimuthDeg", 42.0)))
        iso_el_r = math.radians(float(iso_cam_cfg.get("isoElevationDeg", 28.0)))
        iso_lens = max(24.0, min(140.0, float(iso_cam_cfg.get("isoLens", 56.0))))
        iso_dm = float(iso_cam_cfg.get("distanceMult", round(1.82 * (iso_lens / 45.0), 3)))
        iso_dist = span_all * iso_dm
        c_iso = center_all + Vector((
            iso_dist * math.cos(iso_el_r) * math.sin(iso_az_r),
            -iso_dist * math.cos(iso_el_r) * math.cos(iso_az_r),
            iso_dist * math.sin(iso_el_r),
        ))
        f_cam = (center_all - c_iso).normalized()
        r_cam = f_cam.cross(Vector((0.0, 0.0, 1.0)))
        if r_cam.length < 1e-5:
            r_cam = Vector((1.0, 0.0, 0.0))
        else:
            r_cam.normalize()
        u_cam = r_cam.cross(f_cam).normalized()
        iso_proj = {
            "C": c_iso,
            "F": f_cam,
            "R": r_cam,
            "U": u_cam,
            "fx": iso_lens / 36.0,
            "fy": iso_lens / 27.0,  # 4:3 sensor height (36mm * 3/4)
            "u_min": 1e9,
            "u_max": -1e9,
            "v_min": 1e9,
            "v_max": -1e9,
        }

    # Exact vertex-projected Front Z bounds & ISO perspective UV bounds
    cos_fe, sin_fe = math.cos(front_el_rad), math.sin(front_el_rad)
    z_fe_min, z_fe_max = 1e9, -1e9
    deps = bpy.context.evaluated_depsgraph_get()
    for o in meshes:
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            mw = ev.matrix_world
            for v in me.vertices:
                wp = mw @ v.co
                zf = wp.z * cos_fe + (wp.y - cy_mid) * sin_fe
                if zf < z_fe_min:
                    z_fe_min = zf
                if zf > z_fe_max:
                    z_fe_max = zf
                if iso_proj is not None:
                    dv = wp - iso_proj["C"]
                    zc = dv.dot(iso_proj["F"])
                    if zc > 0.05:
                        ui = (dv.dot(iso_proj["R"]) / zc) * iso_proj["fx"] + 0.5
                        vi = (dv.dot(iso_proj["U"]) / zc) * iso_proj["fy"] + 0.5
                        if ui < iso_proj["u_min"]:
                            iso_proj["u_min"] = ui
                        if ui > iso_proj["u_max"]:
                            iso_proj["u_max"] = ui
                        if vi < iso_proj["v_min"]:
                            iso_proj["v_min"] = vi
                        if vi > iso_proj["v_max"]:
                            iso_proj["v_max"] = vi
        finally:
            ev.to_mesh_clear()
    if z_fe_min >= z_fe_max:
        z_fe_min = mn.z * cos_fe + (mn.y - cy_mid) * sin_fe
        z_fe_max = mx.z * cos_fe + (mx.y - cy_mid) * sin_fe
        if z_fe_min > z_fe_max:
            z_fe_min, z_fe_max = z_fe_max, z_fe_min
    sz_fe = max(1e-4, z_fe_max - z_fe_min)
    if iso_proj is not None and (iso_proj["u_max"] <= iso_proj["u_min"] + 1e-4 or iso_proj["v_max"] <= iso_proj["v_min"] + 1e-4):
        iso_proj = None

    # Clean up any previously applied TriView nodes & images so re-applying is 100% idempotent with zero memory leak
    _strip_triview_ref_projection()

    loaded_imgs: dict[str, bpy.types.Image] = {}
    for k in ("top", "side", "front", "iso"):
        if view_weights.get(k, 1.0) <= 1e-3:
            continue
        if k == "iso" and iso_proj is None:
            continue
        fp = maps.get(k)
        if fp and Path(fp).is_file():
            img = bpy.data.images.load(str(Path(fp).resolve()), check_existing=False)
            img.name = f"__TriViewProj_{k}"
            img.colorspace_settings.name = "sRGB"
            try:
                img.pack()
            except Exception:
                pass
            loaded_imgs[k] = img

    if not loaded_imgs:
        return {"applied": False}

    mats_seen = set()
    applied_mats = 0
    generated_mats = 0
    for o in meshes:
        # Carved drafts normally have no materials. Leave intentional glass,
        # emissive and non-Principled materials untouched.
        if not any(slot.material for slot in o.material_slots):
            base = bpy.data.materials.new(f"{o.name}_Projection")
            base.use_nodes = True
            if not o.material_slots:
                o.data.materials.append(base)
            else:
                for empty_slot in o.material_slots:
                    empty_slot.material = base
            generated_mats += 1
        for slot in o.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes or not mat.node_tree or mat.name in mats_seen:
                continue
            mats_seen.add(mat.name)
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            # Skip emissive lights, transparent glass, and alpha-cutout materials so glow/glass/cutouts stay crisp!
            em_s = bsdf.inputs.get("Emission Strength")
            tr_s = bsdf.inputs.get("Transmission Weight")
            al_s = bsdf.inputs.get("Alpha")
            if (em_s and not em_s.is_linked and float(em_s.default_value) > 0.4) or (tr_s and not tr_s.is_linked and float(tr_s.default_value) > 0.25) or (al_s and not al_s.is_linked and float(al_s.default_value) < 0.85):
                continue

            def _add(ntype: str, tag: str):
                nd = nt.nodes.new(ntype)
                nd.name = f"__TVP_{tag}"
                return nd

            geom = _add("ShaderNodeNewGeometry", "Geom")
            sep_p = _add("ShaderNodeSeparateXYZ", "SepP")
            sep_n = _add("ShaderNodeSeparateXYZ", "SepN")
            nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])
            nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

            def _norm_coord(sock, lo: float, span: float, flip: bool, tag: str):
                m_sub = _add("ShaderNodeMath", f"Sub_{tag}")
                m_sub.operation = "SUBTRACT"
                if flip:
                    m_sub.inputs[0].default_value = lo + span
                    nt.links.new(sock, m_sub.inputs[1])
                else:
                    nt.links.new(sock, m_sub.inputs[0])
                    m_sub.inputs[1].default_value = lo
                m_div = _add("ShaderNodeMath", f"Div_{tag}")
                m_div.operation = "DIVIDE"
                m_div.use_clamp = True
                nt.links.new(m_sub.outputs[0], m_div.inputs[0])
                m_div.inputs[1].default_value = span
                return m_div.outputs[0]

            ux = _norm_coord(sep_p.outputs["X"], mn.x, sx, False, "ux")
            ux_flip = _norm_coord(sep_p.outputs["X"], mn.x, sx, True, "uxf")
            uy = _norm_coord(sep_p.outputs["Y"], mn.y, sy, False, "uy")
            uz = _norm_coord(sep_p.outputs["Z"], mn.z, sz, False, "uz")

            # Compute pitch-aligned Front Z coordinate: z_fe = Z*cos(el) + (Y - cy_mid)*sin(el)
            y_rel = _add("ShaderNodeMath", "YRel")
            y_rel.operation = "SUBTRACT"
            nt.links.new(sep_p.outputs["Y"], y_rel.inputs[0])
            y_rel.inputs[1].default_value = cy_mid
            y_sin = _add("ShaderNodeMath", "YSin")
            y_sin.operation = "MULTIPLY"
            nt.links.new(y_rel.outputs[0], y_sin.inputs[0])
            y_sin.inputs[1].default_value = sin_fe
            z_cos = _add("ShaderNodeMath", "ZCos")
            z_cos.operation = "MULTIPLY"
            nt.links.new(sep_p.outputs["Z"], z_cos.inputs[0])
            z_cos.inputs[1].default_value = cos_fe
            z_fe = _add("ShaderNodeMath", "ZFe")
            z_fe.operation = "ADD"
            nt.links.new(z_cos.outputs[0], z_fe.inputs[0])
            nt.links.new(y_sin.outputs[0], z_fe.inputs[1])
            uz_front = _norm_coord(z_fe.outputs[0], z_fe_min, sz_fe, False, "uzf")

            # Compute sharp normal^6 weights per view so Top/Side/Front stay cleanly separated!
            def _pow6_clamp(sock, tag: str, mode: str):
                m1 = _add("ShaderNodeMath", f"N1_{tag}")
                if mode == "pos":
                    m1.operation = "MAXIMUM"
                    nt.links.new(sock, m1.inputs[0])
                    m1.inputs[1].default_value = 0.0
                elif mode == "neg":
                    m1.operation = "MULTIPLY"
                    nt.links.new(sock, m1.inputs[0])
                    m1.inputs[1].default_value = -1.0
                    m1b = _add("ShaderNodeMath", f"N1b_{tag}")
                    m1b.operation = "MAXIMUM"
                    nt.links.new(m1.outputs[0], m1b.inputs[0])
                    m1b.inputs[1].default_value = 0.0
                    m1 = m1b
                else:
                    m1.operation = "ABSOLUTE"
                    nt.links.new(sock, m1.inputs[0])
                m2 = _add("ShaderNodeMath", f"Pow_{tag}")
                m2.operation = "POWER"
                nt.links.new(m1.outputs[0], m2.inputs[0])
                m2.inputs[1].default_value = normal_power
                vw_sc = view_weights.get(tag, 1.0)
                if vw_sc < 0.999:
                    m3 = _add("ShaderNodeMath", f"VW_{tag}")
                    m3.operation = "MULTIPLY"
                    nt.links.new(m2.outputs[0], m3.inputs[0])
                    m3.inputs[1].default_value = vw_sc
                    return m3.outputs[0]
                return m2.outputs[0]

            # Build per-view image sample + per-channel RGB de-lighting lift + alpha-gated weight
            view_samples: list[tuple[Any, Any]] = []
            specs: list[tuple[str, Any, Any, Any, tuple[float, float, float]]] = [
                ("top", uy, ux_flip, _pow6_clamp(sep_n.outputs["Z"], "top", "pos"), lift_top_rgb),
                ("side", uy, uz, _pow6_clamp(sep_n.outputs["X"], "side", "abs"), lift_side_rgb),
                ("front", ux, uz_front, _pow6_clamp(sep_n.outputs["Y"], "front", "neg"), lift_front_rgb),
            ]
            # Upgrade 5B: Exact 4th-View Perspective ISO Camera Projection for oblique 3/4 surfaces!
            if "iso" in loaded_imgs and iso_proj is not None:
                dv_n = _add("ShaderNodeVectorMath", "IsoDV")
                dv_n.operation = "SUBTRACT"
                nt.links.new(geom.outputs["Position"], dv_n.inputs[0])
                dv_n.inputs[1].default_value = tuple(iso_proj["C"])

                dot_f = _add("ShaderNodeVectorMath", "IsoDotF")
                dot_f.operation = "DOT_PRODUCT"
                nt.links.new(dv_n.outputs["Vector"], dot_f.inputs[0])
                dot_f.inputs[1].default_value = tuple(iso_proj["F"])
                zc_safe = _add("ShaderNodeMath", "IsoZcSafe")
                zc_safe.operation = "MAXIMUM"
                nt.links.new(dot_f.outputs["Value"], zc_safe.inputs[0])
                zc_safe.inputs[1].default_value = 0.05

                dot_r = _add("ShaderNodeVectorMath", "IsoDotR")
                dot_r.operation = "DOT_PRODUCT"
                nt.links.new(dv_n.outputs["Vector"], dot_r.inputs[0])
                dot_r.inputs[1].default_value = tuple(iso_proj["R"])
                div_r = _add("ShaderNodeMath", "IsoDivR")
                div_r.operation = "DIVIDE"
                nt.links.new(dot_r.outputs["Value"], div_r.inputs[0])
                nt.links.new(zc_safe.outputs[0], div_r.inputs[1])
                mul_r = _add("ShaderNodeMath", "IsoMulR")
                mul_r.operation = "MULTIPLY_ADD"
                nt.links.new(div_r.outputs[0], mul_r.inputs[0])
                mul_r.inputs[1].default_value = iso_proj["fx"]
                mul_r.inputs[2].default_value = 0.5
                u_iso = _norm_coord(mul_r.outputs[0], iso_proj["u_min"], max(1e-4, iso_proj["u_max"] - iso_proj["u_min"]), False, "uiso")

                dot_u = _add("ShaderNodeVectorMath", "IsoDotU")
                dot_u.operation = "DOT_PRODUCT"
                nt.links.new(dv_n.outputs["Vector"], dot_u.inputs[0])
                dot_u.inputs[1].default_value = tuple(iso_proj["U"])
                div_u = _add("ShaderNodeMath", "IsoDivU")
                div_u.operation = "DIVIDE"
                nt.links.new(dot_u.outputs["Value"], div_u.inputs[0])
                nt.links.new(zc_safe.outputs[0], div_u.inputs[1])
                mul_u = _add("ShaderNodeMath", "IsoMulU")
                mul_u.operation = "MULTIPLY_ADD"
                nt.links.new(div_u.outputs[0], mul_u.inputs[0])
                mul_u.inputs[1].default_value = iso_proj["fy"]
                mul_u.inputs[2].default_value = 0.5
                v_iso = _norm_coord(mul_u.outputs[0], iso_proj["v_min"], max(1e-4, iso_proj["v_max"] - iso_proj["v_min"]), False, "viso")

                # Incidence normal weight: iso_weight * max(0, dot(N, -F_cam))^4.0 (dominates oblique 3/4 faces!)
                n_dot_i = _add("ShaderNodeVectorMath", "IsoNDot")
                n_dot_i.operation = "DOT_PRODUCT"
                nt.links.new(geom.outputs["Normal"], n_dot_i.inputs[0])
                n_dot_i.inputs[1].default_value = tuple(-iso_proj["F"])
                n_pos_i = _add("ShaderNodeMath", "IsoNPos")
                n_pos_i.operation = "MAXIMUM"
                nt.links.new(n_dot_i.outputs["Value"], n_pos_i.inputs[0])
                n_pos_i.inputs[1].default_value = 0.0
                n_pow_i = _add("ShaderNodeMath", "IsoNPow")
                n_pow_i.operation = "POWER"
                nt.links.new(n_pos_i.outputs[0], n_pow_i.inputs[0])
                n_pow_i.inputs[1].default_value = 6.5
                n_w_i = _add("ShaderNodeMath", "IsoNW")
                n_w_i.operation = "MULTIPLY"
                nt.links.new(n_pow_i.outputs[0], n_w_i.inputs[0])
                n_w_i.inputs[1].default_value = iso_weight
                specs.append(("iso", u_iso, v_iso, n_w_i.outputs[0], lift_iso_rgb))

            for vk, u_sock, v_sock, nw_sock, v_lift_rgb in specs:
                if vk not in loaded_imgs:
                    continue
                comb = _add("ShaderNodeCombineXYZ", f"UV_{vk}")
                nt.links.new(u_sock, comb.inputs["X"])
                nt.links.new(v_sock, comb.inputs["Y"])
                tex = _add("ShaderNodeTexImage", f"Tex_{vk}")
                tex.image = loaded_imgs[vk]
                tex.extension = "EXTEND"
                tex.interpolation = "Linear"
                nt.links.new(comb.outputs["Vector"], tex.inputs["Vector"])
                # Per-view per-channel RGB calibration via VectorMath(MULTIPLY), clamped cleanly to 0.98 linear!
                hsv_v = _add("ShaderNodeHueSaturation", f"Sat_{vk}")
                hsv_v.inputs["Saturation"].default_value = 1.10 if vk == "side" else 1.04
                hsv_v.inputs["Value"].default_value = 1.0
                nt.links.new(tex.outputs["Color"], hsv_v.inputs["Color"])
                sc_v = _add("ShaderNodeVectorMath", f"LiftScale_{vk}")
                sc_v.operation = "MULTIPLY"
                nt.links.new(hsv_v.outputs["Color"], sc_v.inputs[0])
                sc_v.inputs[1].default_value = tuple(max(0.35, min(3.5, float(c))) for c in v_lift_rgb)
                cl_v = _add("ShaderNodeVectorMath", f"LiftClamp_{vk}")
                cl_v.operation = "MINIMUM"
                nt.links.new(sc_v.outputs["Vector"], cl_v.inputs[0])
                cl_v.inputs[1].default_value = (0.98, 0.98, 0.98)
                wg = _add("ShaderNodeMath", f"WGate_{vk}")
                wg.operation = "MULTIPLY"
                nt.links.new(nw_sock, wg.inputs[0])
                nt.links.new(tex.outputs["Alpha"], wg.inputs[1])
                view_samples.append((cl_v.outputs["Vector"], wg.outputs[0]))

            if not view_samples:
                continue

            # Weighted RGB blend across available views: col_acc / max(w_sum, 1e-4)
            col_acc, w_acc = view_samples[0]
            for idx_v in range(1, len(view_samples)):
                c_i, w_i = view_samples[idx_v]
                w_new = _add("ShaderNodeMath", f"WAdd_{idx_v}")
                w_new.operation = "ADD"
                nt.links.new(w_acc, w_new.inputs[0])
                nt.links.new(w_i, w_new.inputs[1])
                w_den = _add("ShaderNodeMath", f"WDen_{idx_v}")
                w_den.operation = "MAXIMUM"
                nt.links.new(w_new.outputs[0], w_den.inputs[0])
                w_den.inputs[1].default_value = 1e-4
                fac = _add("ShaderNodeMath", f"WFac_{idx_v}")
                fac.operation = "DIVIDE"
                fac.use_clamp = True
                nt.links.new(w_i, fac.inputs[0])
                nt.links.new(w_den.outputs[0], fac.inputs[1])
                mx_c = _add("ShaderNodeMix", f"MixV_{idx_v}")
                mx_c.data_type = "RGBA"
                nt.links.new(fac.outputs[0], _mix_sock(mx_c.inputs, "Factor_Float", 0))
                nt.links.new(col_acc, _mix_sock(mx_c.inputs, "A_Color", 6))
                nt.links.new(c_i, _mix_sock(mx_c.inputs, "B_Color", 7))
                col_acc = _mix_sock(mx_c.outputs, "Result_Color", 2)
                w_acc = w_new.outputs[0]

            # Effective blend factor = clamp(w_acc * 2.4, 0, 1) * mat_blend -> underside/occluded keeps procedural PBR!
            w_cl = _add("ShaderNodeMath", "WClamp")
            w_cl.operation = "MULTIPLY"
            w_cl.use_clamp = True
            nt.links.new(w_acc, w_cl.inputs[0])
            w_cl.inputs[1].default_value = 2.4
            eff = _add("ShaderNodeMath", "EffBlend")
            eff.operation = "MULTIPLY"
            eff.use_clamp = True
            nt.links.new(w_cl.outputs[0], eff.inputs[0])
            eff.inputs[1].default_value = blend_strength

            # Splice between existing BaseColor source and Principled BSDF Base Color
            bc_in = bsdf.inputs["Base Color"]
            orig_links = list(bc_in.links)
            orig_val = tuple(bc_in.default_value)
            mx_final = _add("ShaderNodeMix", "FinalMix")
            mx_final.data_type = "RGBA"
            nt.links.new(eff.outputs[0], _mix_sock(mx_final.inputs, "Factor_Float", 0))
            a_final = _mix_sock(mx_final.inputs, "A_Color", 6)
            b_final = _mix_sock(mx_final.inputs, "B_Color", 7)
            res_final = _mix_sock(mx_final.outputs, "Result_Color", 2)
            if orig_links:
                src_sock = orig_links[0].from_socket
                nt.links.remove(orig_links[0])
                nt.links.new(src_sock, a_final)
            else:
                a_final.default_value = orig_val
            nt.links.new(col_acc, b_final)
            nt.links.new(res_final, bc_in)
            applied_mats += 1

    status = {"applied": applied_mats > 0, "materialsProjected": applied_mats,
              "materialsCreated": generated_mats, "views": list(loaded_imgs.keys())}
    if not applied_mats:
        status["reason"] = "没有可投影的材质，请检查节点、透射、自发光或透明属性"
    return status


def _np_erode(mask: "np.ndarray", radius: int = 2) -> "np.ndarray":
    import numpy as np

    if radius <= 0:
        return mask
    m = mask.astype(np.uint8)
    k = 2 * radius + 1
    ph = np.pad(m, ((0, 0), (radius, radius)), mode="constant", constant_values=0)
    z0 = np.zeros((m.shape[0], 1), dtype=np.int32)
    cs = np.concatenate([z0, np.cumsum(ph, axis=1, dtype=np.int32)], axis=1)
    hm = ((cs[:, k:] - cs[:, :-k]) == k).astype(np.uint8)
    pv = np.pad(hm, ((radius, radius), (0, 0)), mode="constant", constant_values=0)
    z1 = np.zeros((1, m.shape[1]), dtype=np.int32)
    csv = np.concatenate([z1, np.cumsum(pv, axis=0, dtype=np.int32)], axis=0)
    return (csv[k:, :] - csv[:-k, :]) == k


def _np_dilate(mask: "np.ndarray", radius: int = 2) -> "np.ndarray":
    if radius <= 0:
        return mask
    return ~_np_erode(~mask, radius=radius)


def _np_tight_crop_fit(rgb: "np.ndarray", size: int = 256) -> tuple["np.ndarray", "np.ndarray"]:
    """Pure-NumPy fast tight-crop-fit (zero PIL dependency inside Blender!) matching blueprint_vision._tight_crop_fit."""
    import numpy as np

    h, w, _ = rgb.shape
    oy_c, ox_c = min(2, h - 1), min(2, w - 1)
    corners = np.array([rgb[oy_c, ox_c], rgb[oy_c, w - 1 - ox_c], rgb[h - 1 - oy_c, ox_c], rgb[h - 1 - oy_c, w - 1 - ox_c]], dtype=np.float32)
    bg = np.median(corners, axis=0)
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
    dist_bg = np.abs(rgb.astype(np.float32) - bg).max(axis=2)
    mask = dist_bg > 14.0
    ys, xs = np.where(mask)
    if len(xs) < 16:
        return np.broadcast_to(bg_u8, (size, size, 3)).copy(), np.zeros((size, size), dtype=bool)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop_rgb = rgb[y0:y1, x0:x1]
    crop_m = mask[y0:y1, x0:x1]
    ch, cw = crop_rgb.shape[:2]
    pad = max(8, size // 20)
    usable = max(16, size - pad * 2)
    scale = usable / max(1, max(ch, cw))
    nh = max(1, int(round(ch * scale)))
    nw = max(1, int(round(cw * scale)))
    ry = np.clip((np.arange(nh) / max(1, nh - 1) * (ch - 1)).round().astype(np.int32), 0, ch - 1)
    rx = np.clip((np.arange(nw) / max(1, nw - 1) * (cw - 1)).round().astype(np.int32), 0, cw - 1)
    rz_rgb = crop_rgb[np.ix_(ry, rx)]
    rz_m = crop_m[np.ix_(ry, rx)]
    out_rgb = np.broadcast_to(bg_u8, (size, size, 3)).copy()
    out_m = np.zeros((size, size), dtype=bool)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    sub_rgb = out_rgb[oy : oy + nh, ox : ox + nw]
    sub_rgb[rz_m] = rz_rgb[rz_m]
    out_m[oy : oy + nh, ox : ox + nw] = rz_m
    return out_rgb, out_m


def _np_sobel_edges(gray: "np.ndarray", inner_mask: "np.ndarray | None" = None) -> "np.ndarray":
    import numpy as np

    p = np.pad(gray.astype(np.float32), 1, mode="edge")
    gx = (-p[:-2, :-2] + p[:-2, 2:] - 2 * p[1:-1, :-2] + 2 * p[1:-1, 2:] - p[2:, :-2] + p[2:, 2:]) / 8.0
    gy = (-p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:] + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) / 8.0
    mag = np.sqrt(gx * gx + gy * gy)
    if inner_mask is not None and int(inner_mask.sum()) > 20:
        norm = max(1e-3, float(np.percentile(mag[inner_mask], 98.5)))
        return (mag / norm > 0.24) & inner_mask
    return mag / max(1e-3, float(np.percentile(mag, 99.0))) > 0.24


def _run_autofit_optimizer(spec: dict, work_dir: Path) -> dict:
    """Step 2 Product Upgrade: In-Process Zero-LLM Multi-Parameter Joint Auto-Fit Optimizer!

    Uses fast headless CPU Cycles (~135ms/view, 2-sample 1-diffuse-bounce, deterministic seed) inside ONE single
    Blender process with memoized Hooke-Jeeves adaptive coordinate/pattern search to jointly optimize:
      - 3-view Silhouette IoU
      - Semantic zone IoU from reference masks
      - Interior Edge F1 (precision + recall against eroded interior edges)
      - Smooth Layer F Blue/Green Ruler Contracts

    Supports TWO modes:
      - Mode A (`transform_groups`): Instantly moves/scales/rotates named object groups in loaded scene.blend (<2ms!)
      - Mode B (`script_path` + `param_space`): Rebuilds parametric script via `ASSETSTUDIO_PARAMS` dict!
    """
    import builtins
    import os
    import time
    import numpy as np

    t_start = time.monotonic()
    bundle_p = Path(str(spec.get("bundleNpzPath") or ""))
    if not bundle_p.is_file():
        raise FileNotFoundError(f"Auto-Fit ref bundle not found: {bundle_p}")
    # Eagerly load all arrays & close ZipFile handle immediately (prevents WinError 32 file locks!)
    with np.load(bundle_p) as ref_npz:
        ref_data = {k: ref_npz[k].copy() for k in ref_npz.files}
    sz = int(ref_data["mask_top"].shape[0]) if "mask_top" in ref_data else int(spec.get("size", 256))
    cam_ang_af = dict(spec.get("cameraAngles") or {})
    front_el = float(cam_ang_af.get("frontElevationDeg", 0.0))
    iso_az_af = float(cam_ang_af.get("isoAzimuthDeg", 42.0))
    iso_el_af = float(cam_ang_af.get("isoElevationDeg", 28.0))
    iso_lens_af = float(cam_ang_af.get("isoLens", 56.0))
    iso_dm_af = float(cam_ang_af.get("distanceMult", round(1.82 * (iso_lens_af / 45.0), 3)))
    include_iso_af = bool(spec.get("includeIso", True)) and ("mask_iso" in ref_data) and int((ref_data["mask_iso"] > 0).sum()) > 32
    ref_rulers = list(spec.get("sideRulers") or [])
    max_evals = max(4, min(96, int(spec.get("maxEvals", 28))))
    script_path = spec.get("scriptPath")
    param_space = dict(spec.get("paramSpace") or {})
    transform_groups = list(spec.get("transformGroups") or [])
    cage_autofit = bool(spec.get("cageAutofit", False))
    mode = "script" if (script_path and param_space) else "transform"

    # Snapshot original transforms & baseline world bbox centroids
    base_transforms: dict[str, tuple[Vector, Euler, Vector, str, Any, Matrix]] = {}
    base_center: dict[str, Vector] = {}
    all_scene_meshes = _scene_mesh_objects(include_guides=False)
    if mode == "transform":
        for o in all_scene_meshes:
            rot_extra = o.rotation_quaternion.copy() if o.rotation_mode == "QUATERNION" else list(o.rotation_axis_angle)
            base_transforms[o.name] = (o.location.copy(), o.rotation_euler.copy(), o.scale.copy(), o.rotation_mode, rot_extra, o.matrix_world.copy())
            w_pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
            ctr = sum(w_pts, Vector((0.0, 0.0, 0.0))) / max(1, len(w_pts))
            base_center[o.name] = ctr

    # Explicit single-mesh 3D local cage rigging when requested via cageAutofit=True
    cage_ctx: dict[str, Any] | None = None
    if mode == "transform" and cage_autofit and len(all_scene_meshes) == 1 and not transform_groups:
        mode = "cage"
        cage_obj = all_scene_meshes[0]
        if cage_obj.data.users > 1:
            cage_obj.data = cage_obj.data.copy()
        n_cv = len(cage_obj.data.vertices)
        if n_cv >= 16:
            co_loc = np.empty(n_cv * 3, dtype=np.float64)
            cage_obj.data.vertices.foreach_get("co", co_loc)
            co_loc = co_loc.reshape((n_cv, 3))
            mw_c = np.array(cage_obj.matrix_world, dtype=np.float64)
            inv_mw_c = np.linalg.inv(mw_c)
            w_base = co_loc @ mw_c[:3, :3].T + mw_c[:3, 3]
            cx0, cy0, cz0 = float(w_base[:, 0].min()), float(w_base[:, 1].min()), float(w_base[:, 2].min())
            cx1, cy1, cz1 = float(w_base[:, 0].max()), float(w_base[:, 1].max()), float(w_base[:, 2].max())
            c_mid = np.array([0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1), 0.5 * (cz0 + cz1)], dtype=np.float64)
            L_c = max(0.5, cy1 - cy0)
            H_c = max(0.25, cz1 - cz0)
            hX_c = max(0.25, 0.5 * (cx1 - cx0))
            u_v = (w_base[:, 1] - cy0) / L_c
            vn_v = (w_base[:, 2] - cz0) / H_c
            ax_v = np.abs(w_base[:, 0] - c_mid[0]) / hX_c
            sgn_x = np.where(w_base[:, 0] >= c_mid[0], 1.0, -1.0)

            def _smooth_box(vals: "np.ndarray", lo: float, hi: float, feather: float) -> "np.ndarray":
                d_lo = np.clip((vals - (lo - feather)) / max(1e-4, feather), 0.0, 1.0)
                d_hi = np.clip(((hi + feather) - vals) / max(1e-4, feather), 0.0, 1.0)
                t = np.minimum(d_lo, d_hi)
                return t * t * (3.0 - 2.0 * t)

            w_uf = _smooth_box(u_v, 0.05, 0.95, 0.08) * _smooth_box(vn_v, 0.50, 1.00, 0.10) * np.clip((ax_v - 0.32) / 0.25, 0.0, 1.0)
            w_lm = _smooth_box(u_v, 0.05, 0.95, 0.08) * _smooth_box(vn_v, 0.00, 0.50, 0.10) * np.clip((ax_v - 0.32) / 0.25, 0.0, 1.0)

            def _zone_pivot(w_arr: "np.ndarray") -> "np.ndarray":
                wsum = float(w_arr.sum())
                if wsum < 1e-3:
                    return c_mid.copy()
                px = float((np.abs(w_base[:, 0] - c_mid[0]) * w_arr).sum() / wsum)
                py = float((w_base[:, 1] * w_arr).sum() / wsum)
                pz = float((w_base[:, 2] * w_arr).sum() / wsum)
                return np.array([px, py, pz], dtype=np.float64)

            cage_ctx = {
                "obj_name": cage_obj.name,
                "w_base": w_base,
                "inv_mw": inv_mw_c,
                "c_mid": c_mid,
                "sgn_x": sgn_x,
                "w_uf": w_uf,
                "piv_uf": _zone_pivot(w_uf),
                "w_lm": w_lm,
                "piv_lm": _zone_pivot(w_lm),
            }
            dz_lim = round(0.036 * L_c, 4)
            transform_groups.extend([
                {"name": "cage_global_sz", "min": -0.06, "max": 0.16, "init": 0.0},
                {"name": "cage_global_sx", "min": -0.08, "max": 0.08, "init": 0.0},
                {"name": "cage_uf_dz", "min": -dz_lim, "max": dz_lim, "init": 0.0},
                {"name": "cage_uf_sz", "min": -0.22, "max": 0.30, "init": 0.0},
                {"name": "cage_uf_rx", "min": -12.0, "max": 12.0, "init": 0.0},
                {"name": "cage_lm_dz", "min": -dz_lim, "max": dz_lim, "init": 0.0},
                {"name": "cage_lm_sz", "min": -0.22, "max": 0.30, "init": 0.0},
                {"name": "cage_lm_rx", "min": -10.0, "max": 10.0, "init": 0.0},
                {"name": "cage_lm_ry", "min": -8.0, "max": 8.0, "init": 0.0},
            ])

    # Build unified parameter vector with validated [lo, hi] and clamped init: [(name, lo, hi, init_val, meta), ...]
    params_def: list[tuple[str, float, float, float, dict]] = []
    if mode == "script":
        for k, cfg in param_space.items():
            if isinstance(cfg, (list, tuple)) and len(cfg) >= 2:
                lo, hi = float(cfg[0]), float(cfg[1])
                if lo > hi:
                    lo, hi = hi, lo
                iv = float(cfg[2]) if len(cfg) >= 3 else 0.5 * (lo + hi)
                params_def.append((str(k), lo, hi, max(lo, min(hi, iv)), {}))
            elif isinstance(cfg, dict):
                lo, hi = float(cfg.get("min", -0.1)), float(cfg.get("max", 0.1))
                if lo > hi:
                    lo, hi = hi, lo
                iv = float(cfg.get("init", 0.5 * (lo + hi)))
                params_def.append((str(k), lo, hi, max(lo, min(hi, iv)), cfg))
    else:
        for gi, g in enumerate(transform_groups):
            if not isinstance(g, dict):
                continue
            pname = str(g.get("name") or f"p_{gi}")
            lo = float(g.get("min", -0.10))
            hi = float(g.get("max", 0.10))
            if lo > hi:
                lo, hi = hi, lo
            iv = float(g.get("init", 0.0))
            params_def.append((pname, lo, hi, max(lo, min(hi, iv)), g))

    if not params_def:
        return {"ok": False, "error": "No transformGroups, paramSpace, or cageAutofit provided for auto_fit."}

    def _parse_side_value(raw_val: Any) -> float | None:
        if raw_val is None:
            return None
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            if float(raw_val) == -1.0:
                return -1.0
            if float(raw_val) == 1.0:
                return 1.0
            return None
        s = str(raw_val).strip().lower()
        if s in ("left", "l", "-1"):
            return -1.0
        if s in ("right", "r", "1", "+1"):
            return 1.0
        return None

    def _resolve_group_objects_and_sides(pname: str, cfg: dict) -> tuple[list[str], dict[str, float]]:
        if any(k in cfg for k in ("prefix", "prefixes", "match")):
            raise ValueError(
                f"Transform group {pname!r} uses disallowed name-prefix/substring matching "
                "('prefix'/'prefixes'/'match'); pass explicit 'objects', 'leftObjects'/'rightObjects'/'pairs', or 'asProps'."
            )
        explicit_objs = cfg.get("objects")
        if explicit_objs is None:
            explicit_objs = cfg.get("objectIds", cfg.get("object_ids"))
        left_objs = cfg.get("leftObjects", cfg.get("left_objects")) or []
        right_objs = cfg.get("rightObjects", cfg.get("right_objects")) or []
        pairs = cfg.get("pairs") or []
        as_props = cfg.get("asProps", cfg.get("as_props"))

        explicit_sides: dict[str, float] = {}
        matched_names: set[str] = set()
        referenced: list[str] = []

        if explicit_objs is not None:
            if not isinstance(explicit_objs, list):
                raise ValueError(f"Transform group {pname!r} 'objects' must be a list of object names")
            for nm in explicit_objs:
                s = str(nm)
                referenced.append(s)
                matched_names.add(s)

        for nm in left_objs:
            s = str(nm)
            referenced.append(s)
            matched_names.add(s)
            explicit_sides[s] = -1.0
        for nm in right_objs:
            s = str(nm)
            referenced.append(s)
            matched_names.add(s)
            if s in explicit_sides and explicit_sides[s] != 1.0:
                raise ValueError(f"Transform group {pname!r} lists {s!r} in both leftObjects and rightObjects")
            explicit_sides[s] = 1.0
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"Transform group {pname!r} 'pairs' entries must be [leftObject, rightObject]")
            l_nm, r_nm = str(pair[0]), str(pair[1])
            referenced.extend((l_nm, r_nm))
            matched_names.add(l_nm)
            matched_names.add(r_nm)
            explicit_sides[l_nm] = -1.0
            explicit_sides[r_nm] = 1.0

        if as_props is not None:
            if not isinstance(as_props, dict) or not as_props:
                raise ValueError(f"Transform group {pname!r} 'asProps' must be a non-empty dict of as_* properties")
            bad_keys = [k for k in as_props if not str(k).startswith("as_")]
            if bad_keys:
                raise ValueError(f"Transform group {pname!r} 'asProps' keys must start with 'as_', got {bad_keys!r}")
            for oname in base_transforms:
                obj = bpy.data.objects.get(oname)
                if obj is None:
                    continue
                if all(obj.get(str(k)) == v for k, v in as_props.items()):
                    matched_names.add(oname)

        if not matched_names and as_props is None and not referenced:
            raise ValueError(
                f"Transform group {pname!r} must specify explicit 'objects', 'leftObjects'/'rightObjects'/'pairs', or 'asProps'."
            )

        missing = sorted({nm for nm in referenced if nm not in base_transforms})
        if missing:
            raise ValueError(
                f"Transform group {pname!r} references unknown object(s): {missing!r} (available: {sorted(base_transforms)})"
            )
        if not matched_names:
            raise ValueError(f"Transform group {pname!r} matched 0 objects")

        mirror_x = bool(cfg.get("mirror_x", cfg.get("mirrorX", False)))
        resolved_sides: dict[str, float] = {}
        if mirror_x:
            for oname in sorted(matched_names):
                if oname in explicit_sides:
                    resolved_sides[oname] = explicit_sides[oname]
                    continue
                obj = bpy.data.objects.get(oname)
                prop_side = _parse_side_value(obj.get("as_side") if obj is not None else None)
                if prop_side is None:
                    raise ValueError(
                        f"Transform group {pname!r} with mirror_x=True cannot determine side for object {oname!r}: "
                        "set custom property 'as_side' ('left'|'right') or supply explicit 'leftObjects'/'rightObjects'/'pairs'."
                    )
                resolved_sides[oname] = prop_side
        return sorted(matched_names), resolved_sides

    group_specs_resolved: dict[str, tuple[list[str], dict[str, float]]] = {}
    if mode == "transform":
        try:
            for pname, _lo, _hi, _iv, cfg in params_def:
                group_specs_resolved[pname] = _resolve_group_objects_and_sides(pname, cfg)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_png = work_dir / "_autofit_frame.png"

    # Snapshot Cycles settings BEFORE modifying so scene.blend NEVER inherits fast-optimizer settings!
    scene0 = bpy.context.scene
    saved_cycles = {
        "engine": scene0.render.engine,
        "world": scene0.world,
        "camera": scene0.camera,
        "film_transparent": scene0.render.film_transparent,
        "file_format": scene0.render.image_settings.file_format,
        "color_mode": scene0.render.image_settings.color_mode,
        "compression": scene0.render.image_settings.compression,
        "samples": scene0.cycles.samples,
        "max_bounces": scene0.cycles.max_bounces,
        "diffuse_bounces": scene0.cycles.diffuse_bounces,
        "glossy_bounces": scene0.cycles.glossy_bounces,
        "transmission_bounces": scene0.cycles.transmission_bounces,
        "use_denoising": scene0.cycles.use_denoising,
        "use_adaptive_sampling": scene0.cycles.use_adaptive_sampling,
        "seed": scene0.cycles.seed,
        "use_animated_seed": scene0.cycles.use_animated_seed,
        "res_x": scene0.render.resolution_x,
        "res_y": scene0.render.resolution_y,
    }
    had_builtin_params = hasattr(builtins, "ASSETSTUDIO_PARAMS")
    prev_builtin_params = getattr(builtins, "ASSETSTUDIO_PARAMS", None)
    prev_env_params = os.environ.get("ASSETSTUDIO_PARAMS_JSON")

    # Reusable studio rig for transform mode (avoids leaking 240+ Light/Camera data-blocks across evals!)
    rig_cam, rig_cam_data = None, None
    last_applied_key: tuple[float, ...] | None = None
    param_names = [p[0] for p in params_def]

    def _vec_key(vec: dict[str, float]) -> tuple[float, ...]:
        return tuple(round(float(vec[k]), 6) for k in param_names)

    def _apply_params(vec: dict[str, float]):
        nonlocal last_applied_key, rig_cam, rig_cam_data
        if mode == "script":
            bpy.ops.wm.read_factory_settings(use_empty=True)
            rig_cam, rig_cam_data = None, None
            setattr(builtins, "ASSETSTUDIO_PARAMS", dict(vec))
            os.environ["ASSETSTUDIO_PARAMS_JSON"] = json.dumps(vec)
            _run_user_script(str(script_path))
        elif mode == "cage" and cage_ctx is not None:
            # Vectorized <4ms C1-smooth bilateral 3D local cage deformation on fused AI meshes!
            obj_c = bpy.data.objects.get(cage_ctx["obj_name"])
            if obj_c is not None:
                wb = cage_ctx["w_base"].copy()
                cm = cage_ctx["c_mid"]
                sx_g = 1.0 + float(vec.get("cage_global_sx", 0.0))
                sz_g = 1.0 + float(vec.get("cage_global_sz", 0.0))
                if abs(sx_g - 1.0) > 1e-6:
                    wb[:, 0] = cm[0] + (wb[:, 0] - cm[0]) * sx_g
                if abs(sz_g - 1.0) > 1e-6:
                    wb[:, 2] = cm[2] + (wb[:, 2] - cm[2]) * sz_g

                def _deform_zone(w_arr: "np.ndarray", piv_abs: "np.ndarray", dz_v: float, sz_v: float, rx_deg: float, ry_deg: float = 0.0):
                    if abs(dz_v) < 1e-6 and abs(sz_v) < 1e-6 and abs(rx_deg) < 1e-4 and abs(ry_deg) < 1e-4:
                        return
                    active = w_arr > 1e-4
                    if not active.any():
                        return
                    wa = w_arr[active]
                    pts = wb[active]
                    sgn = cage_ctx["sgn_x"][active]
                    px = cm[0] + sgn * piv_abs[0] * sx_g
                    py = piv_abs[1]
                    pz = cm[2] + (piv_abs[2] - cm[2]) * sz_g
                    dx = pts[:, 0] - px
                    dy = pts[:, 1] - py
                    dz = pts[:, 2] - pz
                    # Local vertical thickness scale
                    dz2 = dz * (1.0 + sz_v)
                    # Local pitch (rx around X axis) -> adjusts lower-seam / leading-edge slant!
                    if abs(rx_deg) > 1e-4:
                        rr = math.radians(rx_deg)
                        cr, sr = math.cos(rr), math.sin(rr)
                        dy_r = dy * cr - dz2 * sr
                        dz_r = dy * sr + dz2 * cr
                    else:
                        dy_r, dz_r = dy, dz2
                    # Bilateral dihedral roll (ry around Y axis, mirrored across X)
                    if abs(ry_deg) > 1e-4:
                        rr_y = np.radians(ry_deg * sgn)
                        cy_r, sy_r = np.cos(rr_y), np.sin(rr_y)
                        dx_r = dx * cy_r + dz_r * sy_r
                        dz_r2 = -dx * sy_r + dz_r * cy_r
                    else:
                        dx_r, dz_r2 = dx, dz_r
                    tgt_x = px + dx_r
                    tgt_y = py + dy_r
                    tgt_z = pz + dz_r2 + dz_v
                    wb[active, 0] = pts[:, 0] + wa * (tgt_x - pts[:, 0])
                    wb[active, 1] = pts[:, 1] + wa * (tgt_y - pts[:, 1])
                    wb[active, 2] = pts[:, 2] + wa * (tgt_z - pts[:, 2])

                _deform_zone(
                    cage_ctx["w_uf"], cage_ctx["piv_uf"],
                    float(vec.get("cage_uf_dz", 0.0)), float(vec.get("cage_uf_sz", 0.0)), float(vec.get("cage_uf_rx", 0.0)), 0.0,
                )
                _deform_zone(
                    cage_ctx["w_lm"], cage_ctx["piv_lm"],
                    float(vec.get("cage_lm_dz", 0.0)), float(vec.get("cage_lm_sz", 0.0)), float(vec.get("cage_lm_rx", 0.0)), float(vec.get("cage_lm_ry", 0.0)),
                )
                inv_mw = cage_ctx["inv_mw"]
                loc_co = wb @ inv_mw[:3, :3].T + inv_mw[:3, 3]
                obj_c.data.vertices.foreach_set("co", loc_co.astype(np.float32).ravel())
                obj_c.data.update()
                bpy.context.view_layer.update()
        else:
            # Restore exact baseline transforms, then apply all deltas deterministically with per-side group pivoting!
            for oname, (loc0, rot0, scl0, rmode0, rextra0, _mw0) in base_transforms.items():
                obj = bpy.data.objects.get(oname)
                if obj is not None:
                    obj.location = loc0.copy()
                    obj.rotation_mode = rmode0
                    obj.rotation_euler = rot0.copy()
                    if rmode0 == "QUATERNION":
                        obj.rotation_quaternion = rextra0.copy()
                    elif rmode0 == "AXIS_ANGLE":
                        obj.rotation_axis_angle = rextra0
                    obj.scale = scl0.copy()
            bpy.context.view_layer.update()
            for pname, _lo, _hi, _iv, cfg in params_def:
                val = float(vec[pname])
                if abs(val) < 1e-7:
                    continue
                op_kind = str(cfg.get("op") or "translate").lower()
                axis = str(cfg.get("axis") or "z").lower()
                mirror_x = bool(cfg.get("mirror_x", cfg.get("mirrorX", False)))
                ax_idx = {"x": 0, "y": 1, "z": 2}.get(axis, 2)
                matched_list, side_map = group_specs_resolved[pname]
                matched_names = set(matched_list)
                # Filter out children whose ancestor is also matched (prevents 2x double-transform!)
                roots: list[bpy.types.Object] = []
                for oname in matched_list:
                    obj = bpy.data.objects.get(oname)
                    if obj is None:
                        continue
                    anc = obj.parent
                    anc_matched = False
                    while anc is not None:
                        if anc.name in matched_names:
                            anc_matched = True
                            break
                        anc = anc.parent
                    if not anc_matched:
                        roots.append(obj)
                if not roots:
                    continue
                # Compute LIVE pivot (per-side when mirror_x=True, shared group centroid otherwise)
                side_pivots: dict[float, Vector] = {}
                group_pivot: Vector | None = None
                if op_kind in ("scale", "rotate_deg"):
                    if mirror_x:
                        for s_key in (-1.0, 1.0):
                            side_objs = [o for o in roots if side_map.get(o.name) == s_key]
                            if side_objs:
                                pts = []
                                for o_s in side_objs:
                                    wp_s = [o_s.matrix_world @ Vector(c) for c in o_s.bound_box]
                                    pts.append(sum(wp_s, Vector((0.0, 0.0, 0.0))) / max(1, len(wp_s)))
                                if pts:
                                    side_pivots[s_key] = sum(pts, Vector((0.0, 0.0, 0.0))) / float(len(pts))
                    else:
                        pts = []
                        for o_s in roots:
                            wp_s = [o_s.matrix_world @ Vector(c) for c in o_s.bound_box]
                            pts.append(sum(wp_s, Vector((0.0, 0.0, 0.0))) / max(1, len(wp_s)))
                        if pts:
                            group_pivot = sum(pts, Vector((0.0, 0.0, 0.0))) / float(len(pts))
                for obj in roots:
                    s_side = side_map.get(obj.name, 1.0)
                    sign = 1.0
                    if mirror_x:
                        if op_kind == "rotate_deg" and axis == "x":
                            sign = 1.0  # pitch around X stays identical on left/right
                        else:
                            sign = s_side
                    if op_kind == "translate":
                        delta_v = Vector((0.0, 0.0, 0.0))
                        delta_v[ax_idx] = sign * val
                        obj.matrix_world = Matrix.Translation(delta_v) @ obj.matrix_world
                    elif op_kind == "scale":
                        piv = side_pivots.get(s_side, base_center.get(obj.name, Vector((0.0, 0.0, 0.0)))) if mirror_x else (group_pivot if group_pivot is not None else base_center.get(obj.name, Vector((0.0, 0.0, 0.0))))
                        fac = max(0.25, 1.0 + val)
                        if axis == "all":
                            sm = Matrix.Diagonal((fac, fac, fac, 1.0))
                        else:
                            d_vec = [1.0, 1.0, 1.0, 1.0]
                            d_vec[ax_idx] = fac
                            sm = Matrix.Diagonal(tuple(d_vec))
                        obj.matrix_world = Matrix.Translation(piv) @ sm @ Matrix.Translation(-piv) @ obj.matrix_world
                    elif op_kind == "rotate_deg":
                        piv = side_pivots.get(s_side, base_center.get(obj.name, Vector((0.0, 0.0, 0.0)))) if mirror_x else (group_pivot if group_pivot is not None else base_center.get(obj.name, Vector((0.0, 0.0, 0.0))))
                        ax_ch = {"x": "X", "y": "Y", "z": "Z"}.get(axis, "Z")
                        rm = Matrix.Rotation(math.radians(sign * val), 4, ax_ch)
                        obj.matrix_world = Matrix.Translation(piv) @ rm @ Matrix.Translation(-piv) @ obj.matrix_world
                # Flush depsgraph between params so children/subsequent transforms see exact updated matrix_world!
                bpy.context.view_layer.update()
        last_applied_key = _vec_key(vec)

    def _score_current_scene() -> tuple[float, dict]:
        nonlocal rig_cam, rig_cam_data
        scene = bpy.context.scene
        meshes = _scene_mesh_objects(include_guides=False)
        if not meshes:
            return 0.0, {"error": "no_meshes"}
        center, span = _resolve_target_bounds("all", meshes)
        if rig_cam is None or rig_cam.name not in scene.objects:
            rig_cam, rig_cam_data = _setup_studio_lighting_and_cam(scene, center, span, samples=2)
        cam, cam_data = rig_cam, rig_cam_data
        # Fast deterministic headless CPU Cycles (2 samples, 1 diffuse bounce preserves flank color & saturation!)
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 2
        scene.cycles.max_bounces = 1
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 0
        scene.cycles.transmission_bounces = 0
        scene.cycles.use_denoising = False
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.seed = 0
        scene.cycles.use_animated_seed = False
        rw_af, rh_af = 320, 240
        scene.render.resolution_x = rw_af
        scene.render.resolution_y = rh_af
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.compression = 0

        def _fit_rgba_with_alpha(rgba_f: "np.ndarray", size: int) -> tuple["np.ndarray", "np.ndarray"]:
            rgb_u8 = np.clip(rgba_f[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
            m = rgba_f[:, :, 3] > 0.5
            ys, xs = np.where(m)
            if xs.size < 16:
                return np.full((size, size, 3), 245, dtype=np.uint8), np.zeros((size, size), dtype=bool)
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            crop_rgb = rgb_u8[y0:y1, x0:x1]
            crop_m = m[y0:y1, x0:x1]
            ch, cw = crop_m.shape
            pad = max(8, size // 20)
            avail = max(8, size - 2 * pad)
            scale = min(avail / max(1, cw), avail / max(1, ch))
            nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
            iy = np.clip((np.arange(nh) * (ch / float(nh))).astype(np.int32), 0, ch - 1)
            ix = np.clip((np.arange(nw) * (cw / float(nw))).astype(np.int32), 0, cw - 1)
            res_rgb = crop_rgb[iy[:, None], ix[None, :]]
            res_m = crop_m[iy[:, None], ix[None, :]]
            out_rgb = np.full((size, size, 3), 245, dtype=np.uint8)
            out_m = np.zeros((size, size), dtype=bool)
            oy = (size - nh) // 2
            ox = (size - nw) // 2
            out_rgb[oy:oy + nh, ox:ox + nw] = np.where(res_m[:, :, None], res_rgb, 245)
            out_m[oy:oy + nh, ox:ox + nw] = res_m
            return out_rgb, out_m

        sil_list, zone_list, edge_list = [], [], []
        ruler_pen = 0.0
        per_v: dict[str, dict] = {}
        for vk in ("top", "side", "front"):
            if vk == "top":
                cam.location = center + Vector((0.0, 0.0, span * 2.2))
                cam.rotation_euler = Euler((0.0, 0.0, math.pi / 2.0), "XYZ")
                cam_data.ortho_scale = _ortho_scale_for_view("top", meshes, rw_af, rh_af, 1.32, span)
            elif vk == "side":
                cam.location = center + Vector((span * 2.2, 0.0, 0.0))
                cam.rotation_euler = _look_at_euler(cam.location, center)
                cam_data.ortho_scale = _ortho_scale_for_view("side", meshes, rw_af, rh_af, 1.28, span)
            else:
                el_r = math.radians(front_el)
                d_f = span * 2.2
                cam.location = center + Vector((0.0, -d_f * math.cos(el_r), d_f * math.sin(el_r)))
                cam.rotation_euler = _look_at_euler(cam.location, center)
                cam_data.ortho_scale = _ortho_scale_for_view("front", meshes, rw_af, rh_af, 1.30, span)
            cam_data.type = "ORTHO"
            scene.render.filepath = str(tmp_png)
            bpy.ops.render.render(write_still=True)

            img = bpy.data.images.load(str(tmp_png), check_existing=False)
            try:
                iw, ih = img.size[0], img.size[1]
                if iw <= 0 or ih <= 0:
                    continue
                px = np.empty(iw * ih * 4, dtype=np.float32)
                img.pixels.foreach_get(px)
                px = px.reshape((ih, iw, 4))
            finally:
                bpy.data.images.remove(img, do_unlink=True)
            o_rgb, o_m = _fit_rgba_with_alpha(px[::-1, :, :], size=sz)
            r_m = ref_data[f"mask_{vk}"] > 0
            inter = int((r_m & o_m).sum())
            union = int((r_m | o_m).sum())
            sil_iou = float(inter) / max(1, union) * 100.0
            sil_list.append(sil_iou)

            # Universal Chromatic Zone IoU (using Reference's exact discovered HSV hue prototypes — works for ANY color!)
            rf = o_rgb[:, :, 0].astype(np.float32)
            gf = o_rgb[:, :, 1].astype(np.float32)
            bf = o_rgb[:, :, 2].astype(np.float32)
            mx_c = np.maximum(np.maximum(rf, gf), bf)
            mn_c = np.minimum(np.minimum(rf, gf), bf)
            df_c = mx_c - mn_c
            sat = df_c / np.maximum(1.0, mx_c)
            val_c = mx_c / 255.0
            hue_c = np.zeros_like(mx_c)
            nz_h = df_c > 1e-3
            rm_h = nz_h & (mx_c == rf)
            gm_h = nz_h & (~rm_h) & (mx_c == gf)
            bm_h = nz_h & (~rm_h) & (~gm_h)
            hue_c[rm_h] = (60.0 * ((gf[rm_h] - bf[rm_h]) / df_c[rm_h])) % 360.0
            hue_c[gm_h] = (60.0 * ((bf[gm_h] - rf[gm_h]) / df_c[gm_h]) + 120.0) % 360.0
            hue_c[bm_h] = (60.0 * ((rf[bm_h] - gf[bm_h]) / df_c[bm_h]) + 240.0) % 360.0
            lum_c = 0.299 * rf + 0.587 * gf + 0.114 * bf

            protos_v = (spec.get("chromaticPrototypes") or {}).get(vk) or []
            o_zone_map: dict[str, np.ndarray] = {"darkNeutral": o_m & (sat < 0.28) & (lum_c < 88.0)}
            z_scores = []
            for pi_v, pr_v in enumerate(protos_v[:2]):
                hd = np.abs(hue_c - float(pr_v.get("hueCenterDeg", 0.0))) % 360.0
                hd = np.minimum(hd, 360.0 - hd)
                om_z = o_m & (hd <= float(pr_v.get("hueHalfWidthDeg", 30.0))) & (sat >= float(pr_v.get("satMin", 0.18))) & (val_c >= float(pr_v.get("valMin", 0.18)))
                o_zone_map[str(pr_v.get("name", f"accent{pi_v}"))] = om_z
                rk = f"accent{pi_v}_{vk}"
                if rk in ref_data:
                    rm_z = ref_data[rk] > 0
                    if int(rm_z.sum()) > 30:
                        z_scores.append(float((rm_z & om_z).sum()) / max(1, int((rm_z | om_z).sum())) * 100.0)
            z_iou = float(np.mean(z_scores)) if z_scores else sil_iou
            zone_list.append(z_iou)

            # Interior edge F1 (eroded interior mask -> prevents outer contour domination & sparse-edge gaming!)
            o_gray = 0.299 * rf + 0.587 * gf + 0.114 * bf
            inner_ov = _np_erode(r_m & o_m, radius=3)
            o_ed = _np_sobel_edges(o_gray, inner_mask=inner_ov)
            r_ed_dil = ref_data[f"edge_{vk}"] > 0
            r_ed_raw = (ref_data[f"edge_raw_{vk}"] > 0) if f"edge_raw_{vk}" in ref_data else r_ed_dil
            o_ed_cnt = int(o_ed.sum())
            r_ed_cnt = int((r_ed_raw & inner_ov).sum())
            if o_ed_cnt > 12 and r_ed_cnt > 12:
                prec = float((r_ed_dil & o_ed).sum()) / o_ed_cnt
                rec = float((_np_dilate(o_ed, radius=2) & r_ed_raw & inner_ov).sum()) / r_ed_cnt
                e_f1 = (2.0 * prec * rec / max(1e-6, prec + rec)) * 100.0
            else:
                e_f1 = 0.0
            edge_list.append(e_f1)

            # Universal Layer F smooth percentile Blue/Green ruler check on SIDE view (for ALL discovered chromatic/dark zones!)
            if vk == "side" and ref_rulers:
                ys_s, xs_s = np.where(o_m)
                if len(xs_s) > 40:
                    sx0, sx1, sy0, sy1 = int(xs_s.min()), int(xs_s.max()), int(ys_s.min()), int(ys_s.max())
                    sL = max(1.0, float(sx1 - sx0))
                    for rr in ref_rulers:
                        z_key = str(rr.get("zone") or "")
                        o_zm = o_zone_map.get(z_key)
                        if o_zm is None:
                            continue
                        u_pr = float(rr.get("uProbe", 0.5))
                        px_c = max(sx0, min(sx1, int(round(sx0 + u_pr * sL))))
                        band = o_zm[:, max(0, px_c - 3) : min(sz, px_c + 4)]
                        by_idx = np.where(band.any(axis=1))[0]
                        fg_col = np.where(o_m[:, px_c])[0]
                        if len(by_idx) >= 3 and len(fg_col) >= 4:
                            y_bot_p = float(np.percentile(by_idx, 95))
                            y_top_p = float(np.percentile(by_idx, 5))
                            z_bot = (sy1 - y_bot_p) / sL
                            z_top = (sy1 - y_top_p) / sL
                            fg_top = (sy1 - int(fg_col.min())) / sL
                            fg_bot = (sy1 - int(fg_col.max())) / sL
                            dz = abs(z_bot - float(rr.get("zoneBotZOverLen", z_bot)))
                            if dz > 0.015:
                                ruler_pen += 6.0 * ((dz - 0.015) / 0.018)
                            r_ref = rr.get("upperToLowerRatio")
                            if r_ref:
                                if (z_bot - fg_bot) <= 0.005:
                                    ruler_pen += 8.0
                                else:
                                    r_ren = (fg_top - z_bot) / max(0.005, z_bot - fg_bot)
                                    rel = abs(r_ren - float(r_ref)) / max(0.1, float(r_ref))
                                    if rel > 0.14:
                                        ruler_pen += 6.0 * ((rel - 0.14) / 0.15)
                            zh_ref = float(rr.get("zoneHeightOverLen", 0.0))
                            if zh_ref > 0.025:
                                zh_rel = abs((z_top - z_bot) - zh_ref) / zh_ref
                                if zh_rel > 0.16:
                                    ruler_pen += 5.5 * ((zh_rel - 0.16) / 0.16)
                            # Seam & leading-edge slant alignment (prevents trading slant violations for +0.2% silhouette!)
                            ur_rng = rr.get("uRange")
                            if isinstance(ur_rng, (list, tuple)) and len(ur_rng) == 2:
                                x_lo_z = max(sx0, int(round(sx0 + float(ur_rng[0]) * sL)))
                                x_hi_z = min(sx1, int(round(sx0 + float(ur_rng[1]) * sL)))
                                if x_hi_z > x_lo_z + 4:
                                    sub_p = o_zm[:, x_lo_z : x_hi_z + 1]
                                    pys_z, pxs_z = np.where(sub_p)
                                    if len(pxs_z) >= 8:
                                        # Lower-seam slant (GREEN) & leading-edge slant (BLUE)
                                        ls_ref = rr.get("lowerSeamSlantDeg")
                                        if ls_ref is not None:
                                            xs_bot, ys_bot = [], []
                                            for cx_l in range(sub_p.shape[1]):
                                                col_y = np.where(sub_p[:, cx_l])[0]
                                                if col_y.size > 0:
                                                    xs_bot.append(float(cx_l))
                                                    ys_bot.append(float(col_y.max()))
                                            if len(xs_bot) >= 4:
                                                xb_a = np.array(xs_bot, dtype=np.float64)
                                                yb_a = np.array(ys_bot, dtype=np.float64)
                                                slope_b = float(np.polyfit(xb_a, yb_a, 1)[0])
                                                ang_b = math.degrees(math.atan2(slope_b, 1.0))
                                                da_b = abs(ang_b - float(ls_ref))
                                                if da_b > 9.0:
                                                    ruler_pen += 4.5 * ((da_b - 9.0) / 14.0)
                                        le_ref = rr.get("leadingEdgeSlantDeg")
                                        if le_ref is not None:
                                            ys_le, xs_le = [], []
                                            for ry_l in np.unique(pys_z):
                                                row_x = np.where(sub_p[ry_l, :])[0]
                                                if row_x.size > 0:
                                                    ys_le.append(float(ry_l))
                                                    xs_le.append(float(row_x.min()))
                                            if len(ys_le) >= 4:
                                                yl_a = np.array(ys_le, dtype=np.float64)
                                                xl_a = np.array(xs_le, dtype=np.float64)
                                                if float(yl_a.max() - yl_a.min()) >= 3.0:
                                                    slope_l = float(np.polyfit(yl_a, xl_a, 1)[0])
                                                    ang_l = math.degrees(math.atan2(slope_l, 1.0))
                                                    da_l = abs(ang_l - float(le_ref))
                                                    if da_l > 11.0:
                                                        ruler_pen += 4.0 * ((da_l - 11.0) / 15.0)
                        else:
                            ruler_pen += 8.0

            per_v[vk] = {"silIoU": round(sil_iou, 2), "zoneIoU": round(z_iou, 2), "edgeF1": round(e_f1, 2)}

        # Optional 4th view (ISO) silhouette alignment term so protruding sub-parts lock across all 4 views!
        iso_sil_val = None
        if include_iso_af:
            az_i = math.radians(iso_az_af)
            el_i = math.radians(iso_el_af)
            dist_i = span * iso_dm_af
            cam.location = center + Vector((
                dist_i * math.cos(el_i) * math.sin(az_i),
                -dist_i * math.cos(el_i) * math.cos(az_i),
                dist_i * math.sin(el_i),
            ))
            cam.rotation_euler = _look_at_euler(cam.location, center)
            cam_data.type = "PERSP"
            cam_data.lens = iso_lens_af
            scene.render.filepath = str(tmp_png)
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(str(tmp_png), check_existing=False)
            try:
                iw, ih = img.size[0], img.size[1]
                if iw > 0 and ih > 0:
                    px = np.empty(iw * ih * 4, dtype=np.float32)
                    img.pixels.foreach_get(px)
                    px = px.reshape((ih, iw, 4))
                    _, o_mi = _fit_rgba_with_alpha(px[::-1, :, :], size=sz)
                    r_mi = ref_data["mask_iso"] > 0
                    iso_sil_val = float(int((r_mi & o_mi).sum())) / max(1, int((r_mi | o_mi).sum())) * 100.0
                    per_v["iso"] = {"silIoU": round(iso_sil_val, 2)}
            finally:
                bpy.data.images.remove(img, do_unlink=True)

        sil_ortho = float(np.mean(sil_list)) if sil_list else 0.0
        sil_avg = (0.76 * sil_ortho + 0.24 * iso_sil_val) if iso_sil_val is not None else sil_ortho
        zone_avg = float(np.mean(zone_list)) if zone_list else 0.0
        edge_avg = float(np.mean(edge_list)) if edge_list else 0.0
        # Soft-saturating penalty keeps strong gradients across multiple ruler violations!
        soft_pen = 64.0 * (1.0 - math.exp(-ruler_pen / 48.0))
        total = max(0.0, 0.55 * sil_avg + 0.25 * zone_avg + 0.20 * edge_avg - soft_pen)
        return round(total, 3), {
            "silAvg": round(sil_avg, 2),
            "zoneAvg": round(zone_avg, 2),
            "edgeAvg": round(edge_avg, 2),
            "rulerPenalty": round(ruler_pen, 2),
            "perView": per_v,
        }

    # Memoized Hooke-Jeeves Adaptive Coordinate + Pattern Search inside try/finally
    cur = {p[0]: p[3] for p in params_def}
    history: list[dict] = []
    eval_cache: dict[tuple[float, ...], tuple[float, dict]] = {}
    eval_count = 0

    def _eval(vec: dict[str, float]) -> tuple[float, dict]:
        nonlocal eval_count
        vk = _vec_key(vec)
        if vk in eval_cache:
            return eval_cache[vk]
        _apply_params(vec)
        sc, met = _score_current_scene()
        eval_count += 1
        eval_cache[vk] = (sc, met)
        history.append({"eval": eval_count, "score": sc, "rulerPenalty": met.get("rulerPenalty", 0.0), "params": {k: round(v, 4) for k, v in vec.items()}})
        return sc, met

    try:
        best_vec = dict(cur)
        best_score, best_metrics = _eval(best_vec)
        baseline_score = best_score

        for step_frac in (0.28, 0.13, 0.055):
            if eval_count >= max_evals:
                break
            round_start_vec = dict(best_vec)
            round_improved = False
            for pname, lo, hi, _iv, _cfg in params_def:
                if eval_count >= max_evals:
                    break
                step = (hi - lo) * step_frac
                if step <= 1e-6:
                    continue
                for direction in (1.0, -1.0):
                    if eval_count >= max_evals:
                        break
                    cand = dict(best_vec)
                    cand_val = max(lo, min(hi, best_vec[pname] + direction * step))
                    if abs(cand_val - best_vec[pname]) < 1e-6:
                        continue
                    cand[pname] = cand_val
                    sc, met = _eval(cand)
                    # Stability Guard: never accept a tiny silhouette bump that regresses a clean/near-clean internal ruler!
                    cur_rp = float(best_metrics.get("rulerPenalty", 0.0))
                    cand_rp = float(met.get("rulerPenalty", 0.0))
                    ruler_regressed = (cur_rp <= 4.5) and (cand_rp > cur_rp + 1.2)
                    if (not ruler_regressed) and sc > best_score + 0.03:
                        best_score = sc
                        best_vec = cand
                        best_metrics = met
                        round_improved = True
                        break
            if round_improved and eval_count < max_evals:
                pat = {}
                moved = False
                for pname, lo, hi, _iv, _cfg in params_def:
                    delta = best_vec[pname] - round_start_vec[pname]
                    pv = max(lo, min(hi, best_vec[pname] + 0.85 * delta))
                    if abs(pv - best_vec[pname]) > 1e-6:
                        moved = True
                    pat[pname] = pv
                if moved and _vec_key(pat) not in eval_cache:
                    sc, met = _eval(pat)
                    cur_rp_p = float(best_metrics.get("rulerPenalty", 0.0))
                    cand_rp_p = float(met.get("rulerPenalty", 0.0))
                    ruler_reg_p = (cur_rp_p <= 4.5) and (cand_rp_p > cur_rp_p + 1.2)
                    if (not ruler_reg_p) and sc > best_score + 0.03:
                        best_score = sc
                        best_vec = pat
                        best_metrics = met

        # Ensure final scene has exact best parameters applied (skip redundant rebuild if already applied!)
        if last_applied_key != _vec_key(best_vec):
            _apply_params(best_vec)
    finally:
        # CRITICAL: Clean studio rig, restore Cycles bounce/seed settings, unlink temp PNG & restore env/builtins!
        _cleanup_studio_rig(bpy.context.scene)
        sc_cur = bpy.context.scene
        sc_cur.world = saved_cycles["world"]
        sc_cur.camera = saved_cycles["camera"]
        sc_cur.render.engine = saved_cycles["engine"]
        sc_cur.render.film_transparent = saved_cycles["film_transparent"]
        sc_cur.render.image_settings.file_format = saved_cycles["file_format"]
        sc_cur.render.image_settings.color_mode = saved_cycles["color_mode"]
        sc_cur.render.image_settings.compression = saved_cycles["compression"]
        sc_cur.cycles.samples = saved_cycles["samples"]
        sc_cur.cycles.max_bounces = saved_cycles["max_bounces"]
        sc_cur.cycles.diffuse_bounces = saved_cycles["diffuse_bounces"]
        sc_cur.cycles.glossy_bounces = saved_cycles["glossy_bounces"]
        sc_cur.cycles.transmission_bounces = saved_cycles["transmission_bounces"]
        sc_cur.cycles.use_denoising = saved_cycles["use_denoising"]
        sc_cur.cycles.use_adaptive_sampling = saved_cycles["use_adaptive_sampling"]
        sc_cur.cycles.seed = saved_cycles["seed"]
        sc_cur.cycles.use_animated_seed = saved_cycles["use_animated_seed"]
        sc_cur.render.resolution_x = saved_cycles["res_x"]
        sc_cur.render.resolution_y = saved_cycles["res_y"]
        if had_builtin_params:
            setattr(builtins, "ASSETSTUDIO_PARAMS", prev_builtin_params)
        elif hasattr(builtins, "ASSETSTUDIO_PARAMS"):
            delattr(builtins, "ASSETSTUDIO_PARAMS")
        if prev_env_params is None:
            os.environ.pop("ASSETSTUDIO_PARAMS_JSON", None)
        else:
            os.environ["ASSETSTUDIO_PARAMS_JSON"] = prev_env_params
        try:
            if tmp_png.is_file():
                tmp_png.unlink()
        except OSError:
            pass

    return {
        "ok": True,
        "mode": mode,
        "evalCount": eval_count,
        "elapsedSec": round(time.monotonic() - t_start, 2),
        "baselineScore": baseline_score,
        "bestScore": best_score,
        "improvement": round(best_score - baseline_score, 3),
        "bestParams": {k: round(v, 5) for k, v in best_vec.items()},
        "bestMetrics": best_metrics,
        "history": history[-16:],
    }


def _apply_silhouette_ffd_snap(snap_spec: dict | None) -> dict:
    """Progressive Multi-Pass C1-Continuous 3-View Silhouette-Locked FFD Deformation!"""
    if not isinstance(snap_spec, dict):
        return {"applied": False}
    meshes_now = _scene_mesh_objects(include_guides=False)
    is_fused_single = len(meshes_now) == 1
    default_passes = 3 if is_fused_single else 2
    n_passes = max(1, min(5, int(snap_spec.get("passes", default_passes))))
    base_str = max(0.0, min(1.0, float(snap_spec.get("strength", 0.72 if is_fused_single else 0.65))))
    base_md = max(0.01, min(0.14, float(snap_spec.get("maxDispRatio", 0.085 if is_fused_single else 0.055))))
    if base_str <= 1e-3:
        return {"applied": False}

    # Progressive schedule: gentle first pass to avoid overshoot, tighter refinement passes to lock 95%+ silhouette!
    if n_passes == 1:
        pass_mults = [1.0]
    elif n_passes == 2:
        pass_mults = [0.78, 0.85]
    else:
        pass_mults = [0.68, 0.80, 0.88] + [0.85] * (n_passes - 3)

    last_res: dict = {"applied": False}
    total_deformed = 0
    total_front_deformed = 0
    peak_disp = 0.0
    passes_run = 0
    for pm in pass_mults[:n_passes]:
        pspec = dict(snap_spec)
        pspec["strength"] = max(0.05, min(1.0, base_str * pm))
        pspec["maxDispRatio"] = base_md
        res_p = _apply_silhouette_ffd_snap_once(pspec)
        if not res_p.get("applied"):
            break
        last_res = res_p
        passes_run += 1
        total_deformed += int(res_p.get("deformedVerts") or 0)
        total_front_deformed += int(res_p.get("frontDeformedVerts") or 0)
        peak_disp = max(peak_disp, float(res_p.get("maxDisplacementM") or 0.0))
        if float(res_p.get("maxDisplacementM") or 0.0) < 0.0025:
            break

    if passes_run == 0:
        return last_res
    last_res["passesRun"] = passes_run
    last_res["totalDeformedVerts"] = total_deformed
    last_res["totalFrontDeformedVerts"] = total_front_deformed
    last_res["maxDisplacementM"] = round(peak_disp, 4)
    return last_res


def _apply_silhouette_ffd_snap_once(snap_spec: dict | None) -> dict:
    """Single pass of Smooth C1-Continuous 3-View Silhouette-Locked FFD Deformation!

    Align primary shells with the reference envelopes. Use geometric size and
    caller-supplied exclusions to keep rigid sub-parts from deforming.
    """
    import numpy as np

    if not isinstance(snap_spec, dict):
        return {"applied": False}
    env = snap_spec.get("envelopes") if isinstance(snap_spec.get("envelopes"), dict) else snap_spec
    top_env = env.get("top") or {}
    side_env = env.get("side") or {}
    if not top_env.get("halfWidthByU") and not side_env.get("zTopByU"):
        return {"applied": False}

    strength = max(0.0, min(1.0, float(snap_spec.get("strength", 0.65))))
    if strength <= 1e-3:
        return {"applied": False}
    max_disp_ratio = max(0.01, min(0.14, float(snap_spec.get("maxDispRatio", 0.055))))
    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"applied": False}
    is_single_mesh = len(meshes) == 1

    if "excludePrefixes" in snap_spec or "rigidRidePrefixes" in snap_spec:
        raise ValueError("silhouette_snap no longer accepts 'excludePrefixes'/'rigidRidePrefixes'; use exact object names via 'excludeObjects'/'rigidRideObjects'")
    custom_ex_names = {o.name for o in _resolve_exact_objects(snap_spec.get("excludeObjects") or [], meshes, "silhouette_snap.excludeObjects")}
    custom_rr_names = {o.name for o in _resolve_exact_objects(snap_spec.get("rigidRideObjects") or [], meshes, "silhouette_snap.rigidRideObjects")}

    # Purely geometric classification of primary deformable shells vs small rigid attachments (zero asset-specific names!)
    bbox_vols_snap = {}
    for o_s in meshes:
        omn_s, omx_s = _world_bounds([o_s])
        bbox_vols_snap[o_s.name] = max(0.0, (omx_s.x - omn_s.x) * (omx_s.y - omn_s.y) * (omx_s.z - omn_s.z))
    max_vol_snap = max(bbox_vols_snap.values(), default=1.0)

    def _has_nonlocal_modifier(obj: bpy.types.Object) -> bool:
        for m in obj.modifiers:
            if m.type in ("ARRAY", "CURVE", "SCREW", "SKIN"):
                return True
            if m.type == "MIRROR" and (m.use_axis[1] or m.use_axis[2]):
                return True
        return False

    deform_objs: list[bpy.types.Object] = []
    ride_objs: list[bpy.types.Object] = []
    excluded_objs = 0
    skipped_mod_meshes = 0
    for o in meshes:
        role_tag = str(o.get("as_deform_role") or "").lower()
        if not is_single_mesh:
            if role_tag == "rigid" or o.name in custom_ex_names:
                excluded_objs += 1
                continue
            if role_tag == "ride" or o.name in custom_rr_names or (
                not role_tag and bbox_vols_snap.get(o.name, 0.0) < 0.04 * max_vol_snap
            ):
                ride_objs.append(o)
                continue
        if _has_nonlocal_modifier(o):
            skipped_mod_meshes += 1
        else:
            deform_objs.append(o)
    if not deform_objs:
        return {"applied": False, "excludedRigidMeshes": excluded_objs, "skippedModifierMeshes": skipped_mod_meshes}

    # Prevent parent-child double transforms:
    # - Drop any ride_obj whose ancestor is already in ride_objs or deform_objs
    # - Drop any deform_obj whose ancestor is in ride_objs (its parent translates rigidly!)
    ride_names_all = {o.name for o in ride_objs}
    deform_names_all = {o.name for o in deform_objs}

    def _has_ancestor_in(obj: bpy.types.Object, name_set: set[str]) -> bool:
        par = obj.parent
        while par is not None:
            if par.name in name_set:
                return True
            par = par.parent
        return False

    deform_objs = [o for o in deform_objs if not _has_ancestor_in(o, ride_names_all)]
    ride_objs = [o for o in ride_objs if not _has_ancestor_in(o, ride_names_all | deform_names_all)]
    deform_names = {o.name for o in deform_objs}
    if not deform_objs:
        return {"applied": False, "skippedModifierMeshes": skipped_mod_meshes}

    # Collect exact evaluated world-space vertices & edges for ALL meshes (zero rotated-bbox inflation, zero bin dropout!)
    deps = bpy.context.evaluated_depsgraph_get()
    eval_cache: list[tuple[bool, "np.ndarray", "np.ndarray"]] = []
    x0_all, x1_all = 1e9, -1e9
    y0, y1 = 1e9, -1e9
    z0_all, z1_all = 1e9, -1e9
    for o in meshes:
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            n_v = len(me.vertices)
            if n_v == 0:
                continue
            co = np.empty(n_v * 3, dtype=np.float64)
            me.vertices.foreach_get("co", co)
            co = co.reshape((n_v, 3))
            mw_np = np.array(ev.matrix_world, dtype=np.float64)
            w_co = co @ mw_np[:3, :3].T + mw_np[:3, 3]
            n_e = len(me.edges)
            if n_e > 0:
                ed = np.empty(n_e * 2, dtype=np.int32)
                me.edges.foreach_get("vertices", ed)
                ed = ed.reshape((n_e, 2))
            else:
                ed = np.empty((0, 2), dtype=np.int32)
            x0_all = min(x0_all, float(w_co[:, 0].min()))
            x1_all = max(x1_all, float(w_co[:, 0].max()))
            y0 = min(y0, float(w_co[:, 1].min()))
            y1 = max(y1, float(w_co[:, 1].max()))
            z0_all = min(z0_all, float(w_co[:, 2].min()))
            z1_all = max(z1_all, float(w_co[:, 2].max()))
            eval_cache.append((o.name in deform_names, w_co, ed))
        finally:
            ev.to_mesh_clear()

    if not eval_cache or y1 <= y0 + 1e-4:
        return {"applied": False}
    L = max(1e-4, y1 - y0)
    cx_all = 0.5 * (x0_all + x1_all)
    max_disp = max_disp_ratio * L

    N = 64
    us = np.linspace(0.0, 1.0, N)
    y_planes = y0 + us * L
    tot_xmin = np.full(N, 1e9, dtype=np.float64)
    tot_xmax = np.full(N, -1e9, dtype=np.float64)
    tot_zt = np.full(N, -1e9, dtype=np.float64)
    tot_zb = np.full(N, 1e9, dtype=np.float64)
    def_xmin = np.full(N, 1e9, dtype=np.float64)
    def_xmax = np.full(N, -1e9, dtype=np.float64)
    def_zt = np.full(N, -1e9, dtype=np.float64)
    def_zb = np.full(N, 1e9, dtype=np.float64)

    def _accum_pts(is_def: bool, bi: int, xs: "np.ndarray", zs: "np.ndarray"):
        if xs.size == 0:
            return
        xmn, xmx = float(xs.min()), float(xs.max())
        zmn, zmx = float(zs.min()), float(zs.max())
        if xmn < tot_xmin[bi]:
            tot_xmin[bi] = xmn
        if xmx > tot_xmax[bi]:
            tot_xmax[bi] = xmx
        if zmx > tot_zt[bi]:
            tot_zt[bi] = zmx
        if zmn < tot_zb[bi]:
            tot_zb[bi] = zmn
        if is_def:
            if xmn < def_xmin[bi]:
                def_xmin[bi] = xmn
            if xmx > def_xmax[bi]:
                def_xmax[bi] = xmx
            if zmx > def_zt[bi]:
                def_zt[bi] = zmx
            if zmn < def_zb[bi]:
                def_zb[bi] = zmn

    for is_def, w_co, ed in eval_cache:
        # 1. Vertices binned directly
        v_bins = np.clip(np.rint(((w_co[:, 1] - y0) / L) * (N - 1)).astype(np.int32), 0, N - 1)
        for bi in np.unique(v_bins):
            m = v_bins == bi
            _accum_pts(is_def, int(bi), w_co[m, 0], w_co[m, 2])
        # 2. Vectorized edge-plane intersections eliminate sparse-vertex bin dropouts & keel/deck aliasing!
        if ed.shape[0] > 0:
            p0 = w_co[ed[:, 0]]
            p1 = w_co[ed[:, 1]]
            y_lo = np.minimum(p0[:, 1], p1[:, 1])
            y_hi = np.maximum(p0[:, 1], p1[:, 1])
            dy = p1[:, 1] - p0[:, 1]
            non_flat = np.abs(dy) > 1e-6
            if non_flat.any():
                p0f, p1f = p0[non_flat], p1[non_flat]
                ylf, yhf, dyf = y_lo[non_flat], y_hi[non_flat], dy[non_flat]
                for bi in range(N):
                    yp = y_planes[bi]
                    hit = (ylf <= yp) & (yhf >= yp)
                    if not hit.any():
                        continue
                    t_e = (yp - p0f[hit, 1]) / dyf[hit]
                    ix = p0f[hit, 0] + t_e * (p1f[hit, 0] - p0f[hit, 0])
                    iz = p0f[hit, 2] + t_e * (p1f[hit, 2] - p0f[hit, 2])
                    _accum_pts(is_def, bi, ix, iz)

    def _fill_empty(arr: "np.ndarray", valid: "np.ndarray", fallback: float) -> "np.ndarray":
        out = arr.copy()
        idx = np.where(valid)[0]
        if idx.size == 0:
            out[:] = fallback
        elif idx.size < N:
            out[~valid] = np.interp(np.where(~valid)[0], idx, arr[idx])
        return out

    tot_valid_x = tot_xmax > tot_xmin
    def_valid_x = def_xmax > def_xmin
    tot_hw = np.where(tot_valid_x, 0.5 * (tot_xmax - tot_xmin), 0.0)
    def_hw = np.where(def_valid_x, 0.5 * (def_xmax - def_xmin), 0.0)
    tot_hw = _fill_empty(tot_hw, tot_valid_x, 0.0)
    def_hw = _fill_empty(def_hw, def_valid_x, 0.0)
    tot_zt = _fill_empty(tot_zt, tot_zt > -1e8, z1_all)
    tot_zb = _fill_empty(tot_zb, tot_zb < 1e8, z0_all)
    def_zt = _fill_empty(def_zt, def_zt > -1e8, z1_all)
    def_zb = _fill_empty(def_zb, def_zb < 1e8, z0_all)

    def _interp_1d(u_arr: "np.ndarray", pts: list[list[float]]) -> "np.ndarray":
        xs = np.array([float(p[0]) for p in pts], dtype=np.float64)
        ys = np.array([float(p[1]) for p in pts], dtype=np.float64)
        return np.interp(u_arr, xs, ys)

    def _smooth5(arr: "np.ndarray") -> "np.ndarray":
        p = np.pad(arr, 2, mode="edge")
        return 0.10 * p[:-4] + 0.20 * p[1:-3] + 0.40 * p[2:-2] + 0.20 * p[3:-1] + 0.10 * p[4:]

    # 1. Compute gated, C1-smoothed TOP X-scale ratio per station u (centered around cx_all)
    sx_arr = np.ones(N, dtype=np.float64)
    top_gate_arr = np.zeros(N, dtype=np.float64)
    if top_env.get("halfWidthByU"):
        ref_hw = _interp_1d(us, top_env["halfWidthByU"]) * L
        for i in range(N):
            if def_hw[i] > 0.03 * L and tot_hw[i] > 0.03 * L and ref_hw[i] > 0.02 * L:
                dom = def_hw[i] / max(1e-5, tot_hw[i])
                gate = max(0.0, min(1.0, (dom - 0.88) / 0.09))
                top_gate_arr[i] = gate
                tip_g = min(1.0, us[i] / 0.05) * min(1.0, (1.0 - us[i]) / 0.04)
                raw_ratio = max(0.84, min(1.18, ref_hw[i] / def_hw[i]))
                sx_arr[i] = 1.0 + (raw_ratio - 1.0) * strength * gate * tip_g
        sx_arr = _smooth5(_smooth5(sx_arr))

    # 2. Compute gated, C1-smoothed SIDE top & bottom Z displacements per station u
    # Align vertical midpoints so any global H/L mismatch splits evenly top/bottom instead of detaching the deck!
    dzt_arr = np.zeros(N, dtype=np.float64)
    dzb_arr = np.zeros(N, dtype=np.float64)
    if side_env.get("zTopByU") and side_env.get("zBotByU"):
        ref_zt_norm = _interp_1d(us, side_env["zTopByU"])
        ref_zb_norm = _interp_1d(us, side_env["zBotByU"])
        side_aspect = float(side_env.get("aspect") or max(1e-4, float(ref_zt_norm.max() - ref_zb_norm.min())))
        z_base = 0.5 * (z0_all + z1_all) - 0.5 * side_aspect * L
        ref_zt = z_base + ref_zt_norm * L
        ref_zb = z_base + ref_zb_norm * L
        for i in range(N):
            tip_g = min(1.0, us[i] / 0.04) * min(1.0, (1.0 - us[i]) / 0.03)
            gap_t = tot_zt[i] - def_zt[i]
            gate_t = max(0.0, min(1.0, 1.0 - (gap_t - 0.008 * L) / (0.025 * L)))
            dzt_arr[i] = max(-max_disp, min(max_disp, (ref_zt[i] - def_zt[i]) * strength * gate_t * tip_g))
            gap_b = def_zb[i] - tot_zb[i]
            gate_b = max(0.0, min(1.0, 1.0 - (gap_b - 0.008 * L) / (0.025 * L)))
            dzb_arr[i] = max(-max_disp, min(max_disp, (ref_zb[i] - def_zb[i]) * strength * gate_b * tip_g))
        dzt_arr = _smooth5(_smooth5(dzt_arr))
        dzb_arr = _smooth5(_smooth5(dzb_arr))

    def _eval_field(wx: float, wy: float, wz: float) -> tuple[float, float, float]:
        u = max(0.0, min(1.0, (wy - y0) / L))
        f_idx = u * (N - 1)
        i0 = min(N - 2, max(0, int(f_idx)))
        t = f_idx - i0
        sx = (1.0 - t) * sx_arr[i0] + t * sx_arr[i0 + 1]
        dzt = (1.0 - t) * dzt_arr[i0] + t * dzt_arr[i0 + 1]
        dzb = (1.0 - t) * dzb_arr[i0] + t * dzb_arr[i0 + 1]
        zb_loc = (1.0 - t) * def_zb[i0] + t * def_zb[i0 + 1]
        zt_loc = (1.0 - t) * def_zt[i0] + t * def_zt[i0 + 1]
        if zt_loc > zb_loc + 0.02:
            v_loc = max(0.0, min(1.0, (wz - zb_loc) / (zt_loc - zb_loc)))
        else:
            v_loc = 0.5
        dz = (1.0 - v_loc) * dzb + v_loc * dzt
        nx = cx_all + (wx - cx_all) * sx
        dx = max(-max_disp, min(max_disp, nx - wx))
        return wx + dx, wy, wz + dz

    # Apply smooth field to every deformable mesh vertex (ensuring single-user mesh data & non-singular transform!)
    deformed_verts = 0
    max_applied = 0.0
    for o in deform_objs:
        mw = o.matrix_world
        if abs(mw.determinant()) < 1e-10:
            continue
        inv_mw = mw.inverted()
        if o.data.users > 1:
            o.data = o.data.copy()
        for v in o.data.vertices:
            wp = mw @ v.co
            nx, ny, nz = _eval_field(float(wp.x), float(wp.y), float(wp.z))
            disp = math.sqrt((nx - wp.x) ** 2 + (nz - wp.z) ** 2)
            if disp > 1e-6:
                v.co = inv_mw @ Vector((nx, ny, nz))
                deformed_verts += 1
                if disp > max_applied:
                    max_applied = disp
        o.data.update()

    # Rigidly translate surface-mounted trims in true world space (parent-safe, zero oval distortion!)
    ridden_objs = 0
    for o in ride_objs:
        w_pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
        ctr = sum(w_pts, Vector((0.0, 0.0, 0.0))) / max(1, len(w_pts))
        nx, ny, nz = _eval_field(float(ctr.x), float(ctr.y), float(ctr.z))
        delta_w = Vector((nx - ctr.x, 0.0, nz - ctr.z))
        if o.parent is None:
            o.location += delta_w
        else:
            pmat = (o.parent.matrix_world @ o.matrix_parent_inverse).to_3x3()
            if abs(pmat.determinant()) < 1e-10:
                continue
            o.location += pmat.inverted() @ delta_w
        ridden_objs += 1

    bpy.context.view_layer.update()

    # Pass 2 (Upgrade 4A): Pitch-Aligned Gated FRONT Cross-Section Contour Lock using front.halfWidthByV!
    # Projects along exact FRONT pitch axis z_fe = z*cos(el) + (y - cy)*sin(el) AND protects Pass 1 TOP outer rim!
    front_env = env.get("front") or {}
    front_el_deg = float(snap_spec.get("frontElevationDeg", 0.0))
    front_deformed_verts = 0
    front_applied = False
    if front_env.get("halfWidthByV") and abs(front_el_deg) <= 12.0:
        cos_fe = math.cos(math.radians(front_el_deg))
        sin_fe = math.sin(math.radians(front_el_deg))
        cy_f = 0.5 * (y0 + y1)
        deps2 = bpy.context.evaluated_depsgraph_get()
        eval_f: list[tuple[bool, "np.ndarray", "np.ndarray", "np.ndarray"]] = []
        fx0, fx1, fz0, fz1 = 1e9, -1e9, 1e9, -1e9
        for o in meshes:
            ev = o.evaluated_get(deps2)
            me = ev.to_mesh()
            try:
                nv = len(me.vertices)
                if nv == 0:
                    continue
                co = np.empty(nv * 3, dtype=np.float64)
                me.vertices.foreach_get("co", co)
                co = co.reshape((nv, 3))
                mw_np = np.array(ev.matrix_world, dtype=np.float64)
                w_co = co @ mw_np[:3, :3].T + mw_np[:3, 3]
                z_fe_v = w_co[:, 2] * cos_fe + (w_co[:, 1] - cy_f) * sin_fe
                ne = len(me.edges)
                if ne > 0:
                    ed = np.empty(ne * 2, dtype=np.int32)
                    me.edges.foreach_get("vertices", ed)
                    ed = ed.reshape((ne, 2))
                else:
                    ed = np.empty((0, 2), dtype=np.int32)
                fx0 = min(fx0, float(w_co[:, 0].min()))
                fx1 = max(fx1, float(w_co[:, 0].max()))
                fz0 = min(fz0, float(z_fe_v.min()))
                fz1 = max(fz1, float(z_fe_v.max()))
                eval_f.append((o.name in deform_names, w_co, z_fe_v, ed))
            finally:
                ev.to_mesh_clear()

        H_fe = max(1e-4, fz1 - fz0)
        cx_f = 0.5 * (fx0 + fx1)
        if eval_f and H_fe > 0.05:
            vs = np.linspace(0.0, 1.0, N)
            z_planes = fz0 + vs * H_fe
            ft_xmn = np.full(N, 1e9, dtype=np.float64)
            ft_xmx = np.full(N, -1e9, dtype=np.float64)
            fd_xmn = np.full(N, 1e9, dtype=np.float64)
            fd_xmx = np.full(N, -1e9, dtype=np.float64)

            def _accum_z(is_d: bool, bi: int, xs: "np.ndarray"):
                if xs.size == 0:
                    return
                xmn, xmx = float(xs.min()), float(xs.max())
                if xmn < ft_xmn[bi]:
                    ft_xmn[bi] = xmn
                if xmx > ft_xmx[bi]:
                    ft_xmx[bi] = xmx
                if is_d:
                    if xmn < fd_xmn[bi]:
                        fd_xmn[bi] = xmn
                    if xmx > fd_xmx[bi]:
                        fd_xmx[bi] = xmx

            for is_d, w_co, z_fe_v, ed in eval_f:
                z_bins = np.clip(np.rint(((z_fe_v - fz0) / H_fe) * (N - 1)).astype(np.int32), 0, N - 1)
                for bi in np.unique(z_bins):
                    _accum_z(is_d, int(bi), w_co[z_bins == bi, 0])
                if ed.shape[0] > 0:
                    z0_e, z1_e = z_fe_v[ed[:, 0]], z_fe_v[ed[:, 1]]
                    x0_e, x1_e = w_co[ed[:, 0], 0], w_co[ed[:, 1], 0]
                    z_lo = np.minimum(z0_e, z1_e)
                    z_hi = np.maximum(z0_e, z1_e)
                    dz_e = z1_e - z0_e
                    nf = np.abs(dz_e) > 1e-6
                    if nf.any():
                        z0f, x0f, x1f = z0_e[nf], x0_e[nf], x1_e[nf]
                        zlf, zhf, dzf = z_lo[nf], z_hi[nf], dz_e[nf]
                        for bi in range(N):
                            zp = z_planes[bi]
                            hit = (zlf <= zp) & (zhf >= zp)
                            if not hit.any():
                                continue
                            te = (zp - z0f[hit]) / dzf[hit]
                            _accum_z(is_d, bi, x0f[hit] + te * (x1f[hit] - x0f[hit]))

            ft_v = ft_xmx > ft_xmn
            fd_v = fd_xmx > fd_xmn
            ft_hw = _fill_empty(np.where(ft_v, 0.5 * (ft_xmx - ft_xmn), 0.0), ft_v, 0.0)
            fd_hw = _fill_empty(np.where(fd_v, 0.5 * (fd_xmx - fd_xmn), 0.0), fd_v, 0.0)
            ref_fhw = _interp_1d(vs, front_env["halfWidthByV"]) * H_fe
            front_str = 0.45 * strength
            max_fdisp = 0.55 * max_disp
            sx_z = np.ones(N, dtype=np.float64)
            for i in range(N):
                if fd_hw[i] > 0.06 * H_fe and ft_hw[i] > 0.06 * H_fe and ref_fhw[i] > 0.04 * H_fe:
                    dom_f = fd_hw[i] / max(1e-5, ft_hw[i])
                    gate_f = max(0.0, min(1.0, (dom_f - 0.88) / 0.09))
                    tip_f = min(1.0, vs[i] / 0.06) * min(1.0, (1.0 - vs[i]) / 0.05)
                    rr_f = max(0.88, min(1.14, ref_fhw[i] / fd_hw[i]))
                    sx_z[i] = 1.0 + (rr_f - 1.0) * front_str * gate_f * tip_f
            sx_z = _smooth5(_smooth5(sx_z))
            if float(np.max(np.abs(sx_z - 1.0))) > 1e-4:
                front_applied = True
                for o in deform_objs:
                    mw = o.matrix_world
                    if abs(mw.determinant()) < 1e-10:
                        continue
                    inv_mw = mw.inverted()
                    for v in o.data.vertices:
                        wp = mw @ v.co
                        z_fe_p = float(wp.z) * cos_fe + (float(wp.y) - cy_f) * sin_fe
                        vf = max(0.0, min(1.0, (z_fe_p - fz0) / H_fe))
                        fi = vf * (N - 1)
                        i0 = min(N - 2, max(0, int(fi)))
                        tf = fi - i0
                        sxz = (1.0 - tf) * sx_z[i0] + tf * sx_z[i0 + 1]
                        # Protect Pass 1 outer TOP rim where TOP silhouette is already locked!
                        u_p = max(0.0, min(1.0, (float(wp.y) - y0) / L))
                        ui = min(N - 1, max(0, int(round(u_p * (N - 1)))))
                        top_rim_prot = 1.0
                        if top_gate_arr[ui] > 0.0 and def_hw[ui] > 0.03 * L and abs(float(wp.x) - cx_all) >= 0.84 * def_hw[ui]:
                            top_rim_prot = 1.0 - top_gate_arr[ui]
                        dx_f = max(-max_fdisp, min(max_fdisp, (float(wp.x) - cx_f) * (sxz - 1.0) * top_rim_prot))
                        if abs(dx_f) > 1e-6:
                            v.co = inv_mw @ Vector((float(wp.x) + dx_f, float(wp.y), float(wp.z)))
                            front_deformed_verts += 1
                            if abs(dx_f) > max_applied:
                                max_applied = abs(dx_f)
                    o.data.update()
                for o in ride_objs:
                    w_pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
                    ctr = sum(w_pts, Vector((0.0, 0.0, 0.0))) / max(1, len(w_pts))
                    z_fe_c = float(ctr.z) * cos_fe + (float(ctr.y) - cy_f) * sin_fe
                    vf = max(0.0, min(1.0, (z_fe_c - fz0) / H_fe))
                    fi = vf * (N - 1)
                    i0 = min(N - 2, max(0, int(fi)))
                    tf = fi - i0
                    sxz = (1.0 - tf) * sx_z[i0] + tf * sx_z[i0 + 1]
                    u_c = max(0.0, min(1.0, (float(ctr.y) - y0) / L))
                    ui = min(N - 1, max(0, int(round(u_c * (N - 1)))))
                    top_rim_prot = 1.0
                    if top_gate_arr[ui] > 0.0 and def_hw[ui] > 0.03 * L and abs(float(ctr.x) - cx_all) >= 0.84 * def_hw[ui]:
                        top_rim_prot = 1.0 - top_gate_arr[ui]
                    dx_f = max(-max_fdisp, min(max_fdisp, (float(ctr.x) - cx_f) * (sxz - 1.0) * top_rim_prot))
                    if abs(dx_f) > 1e-6:
                        delta_w = Vector((dx_f, 0.0, 0.0))
                        if o.parent is None:
                            o.location += delta_w
                        else:
                            pmat = (o.parent.matrix_world @ o.matrix_parent_inverse).to_3x3()
                            if abs(pmat.determinant()) >= 1e-10:
                                o.location += pmat.inverted() @ delta_w
                bpy.context.view_layer.update()

    return {
        "applied": True,
        "strength": strength,
        "deformedMeshes": len(deform_objs),
        "deformedVerts": deformed_verts,
        "frontPassApplied": front_applied,
        "frontDeformedVerts": front_deformed_verts,
        "excludedRigidMeshes": excluded_objs,
        "rigidRiddenMeshes": ridden_objs,
        "skippedModifierMeshes": skipped_mod_meshes,
        "maxDisplacementM": round(max_applied, 4),
    }


def _framed_iso_distance(corners, az, el, lens, aspect=4.0/3.0):
    """Minimum camera distance for a 36 mm sensor with a 4% safe frame per edge.

    Corners are relative to the aim point. Account for perspective depth at
    each corner; a longest-side multiplier clips tall and near-square props.
    """
    normal = Vector((math.cos(el)*math.sin(az),-math.cos(el)*math.cos(az),math.sin(el)))
    right = Vector((math.cos(az),math.sin(az),0))
    up = normal.cross(right)
    scale = lens/(18.0*.92)
    return max(v.dot(normal)+scale*max(abs(v.dot(right)),aspect*abs(v.dot(up))) for v in corners)


def _optimize_iso_camera(iso_spec: dict, work_dir: Path) -> dict:
    """Upgrade 3 (100% Zero-LLM): In-Process Headless ISO Camera (azimuth, elevation, lens) Auto-Solver!

    Uses ultra-fast 1-sample 0-bounce 256x192 Cycles (~70ms/eval, ~1.5s total) with memoized Hooke-Jeeves search
    to directly maximize 2D Silhouette IoU against the clean shadow-free reference ISO mask in `ref_fit_bundle.npz`!
    Eliminates false ISO angle penalties & restores true 3D curvature NCC!
    """
    import time
    import numpy as np

    t0 = time.monotonic()
    bundle_p = Path(str(iso_spec.get("bundleNpzPath") or ""))
    if not bundle_p.is_file():
        return {"ok": False, "error": f"Bundle not found: {bundle_p}"}
    with np.load(bundle_p) as ref_npz:
        if "mask_iso" not in ref_npz.files:
            return {"ok": False, "error": "mask_iso not present in ref bundle"}
        ref_iso = (ref_npz["mask_iso"] > 0).copy()
        ref_front = (ref_npz["mask_front"] > 0).copy() if "mask_front" in ref_npz.files else None
    if int(ref_iso.sum()) < 32:
        return {"ok": False, "error": "Empty mask_iso"}

    sz = int(ref_iso.shape[0])
    cam_ang = iso_spec.get("cameraAngles") or {}
    init_az = float(iso_spec.get("initAzimuthDeg", cam_ang.get("isoAzimuthDeg", 42.0)))
    init_el = float(iso_spec.get("initElevationDeg", cam_ang.get("isoElevationDeg", 28.0)))
    init_lens = max(38.0, min(110.0, float(iso_spec.get("initLens", cam_ang.get("isoLens", 56.0)))))
    init_front_el = float(cam_ang.get("frontElevationDeg", 0.0))
    max_evals = max(12, min(48, int(iso_spec.get("maxEvals", 32))))

    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"ok": False, "error": "No meshes in scene"}
    center, span = _resolve_target_bounds("all", meshes)
    fit_corners = [obj.matrix_world @ Vector(point) - center for obj in meshes for point in obj.bound_box]

    def fit_distance(az, el, lens):
        return max(span*1.82*(lens/45.0), _framed_iso_distance(fit_corners, az, el, lens))

    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_png = work_dir / "_isofit_frame.png"
    scene = bpy.context.scene
    saved_cycles = {
        "engine": scene.render.engine,
        "device": scene.cycles.device,
        "world": scene.world,
        "camera": scene.camera,
        "film_transparent": scene.render.film_transparent,
        "file_format": scene.render.image_settings.file_format,
        "color_mode": scene.render.image_settings.color_mode,
        "compression": scene.render.image_settings.compression,
        "view_transform": scene.view_settings.view_transform,
        "samples": scene.cycles.samples,
        "max_bounces": scene.cycles.max_bounces,
        "diffuse_bounces": scene.cycles.diffuse_bounces,
        "glossy_bounces": scene.cycles.glossy_bounces,
        "transmission_bounces": scene.cycles.transmission_bounces,
        "use_denoising": scene.cycles.use_denoising,
        "use_adaptive_sampling": scene.cycles.use_adaptive_sampling,
        "seed": scene.cycles.seed,
        "use_animated_seed": scene.cycles.use_animated_seed,
        "res_x": scene.render.resolution_x,
        "res_y": scene.render.resolution_y,
    }

    cache: dict[tuple[float, float, float], float] = {}
    eval_count = 0
    best_az, best_el, best_lens = init_az, init_el, init_lens
    best_iou = 0.0
    base_iou = 0.0
    best_front_el = init_front_el
    best_front_iou: float | None = None

    try:
        cam, cam_data = _setup_studio_lighting_and_cam(scene, center, span, samples=1)
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 1
        scene.cycles.max_bounces = 0
        scene.cycles.diffuse_bounces = 0
        scene.cycles.glossy_bounces = 0
        scene.cycles.transmission_bounces = 0
        scene.cycles.use_denoising = False
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.seed = 0
        scene.cycles.use_animated_seed = False
        scene.render.resolution_x = 256
        scene.render.resolution_y = 192
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.compression = 0
        cam_data.type = "PERSP"

        def _fit_alpha_mask(alpha_2d: "np.ndarray", size: int) -> "np.ndarray":
            m = alpha_2d > 0.5
            ys, xs = np.where(m)
            if xs.size < 16:
                return np.zeros((size, size), dtype=bool)
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            crop_m = m[y0:y1, x0:x1]
            ch, cw = crop_m.shape
            pad = max(8, size // 20)
            avail = max(8, size - 2 * pad)
            scale = min(avail / max(1, cw), avail / max(1, ch))
            nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
            iy = np.clip((np.arange(nh) * (ch / float(nh))).astype(np.int32), 0, ch - 1)
            ix = np.clip((np.arange(nw) * (cw / float(nw))).astype(np.int32), 0, cw - 1)
            res = crop_m[iy[:, None], ix[None, :]]
            out_m = np.zeros((size, size), dtype=bool)
            oy = (size - nh) // 2
            ox = (size - nw) // 2
            out_m[oy:oy + nh, ox:ox + nw] = res
            return out_m

        def _eval_iso(az_deg: float, el_deg: float, lens_mm: float) -> float:
            nonlocal eval_count
            key = (round(az_deg, 2), round(el_deg, 2), round(lens_mm, 1))
            if key in cache:
                return cache[key]
            az = math.radians(az_deg)
            el = math.radians(el_deg)
            dist = fit_distance(az,el,lens_mm)
            cam.location = center + Vector((
                dist * math.cos(el) * math.sin(az),
                -dist * math.cos(el) * math.cos(az),
                dist * math.sin(el),
            ))
            cam.rotation_euler = _look_at_euler(cam.location, center)
            cam_data.lens = lens_mm
            scene.render.filepath = str(tmp_png)
            bpy.ops.render.render(write_still=True)

            img = bpy.data.images.load(str(tmp_png), check_existing=False)
            try:
                iw, ih = img.size[0], img.size[1]
                if iw <= 0 or ih <= 0:
                    return 0.0
                px = np.empty(iw * ih * 4, dtype=np.float32)
                img.pixels.foreach_get(px)
                px = px.reshape((ih, iw, 4))
            finally:
                bpy.data.images.remove(img, do_unlink=True)
            # Exact alpha silhouette from film_transparent=True (zero specular white-surface dropout!)
            o_m = _fit_alpha_mask(px[::-1, :, 3], size=sz)
            iou = float(int((ref_iso & o_m).sum())) / max(1, int((ref_iso | o_m).sum())) * 100.0
            eval_count += 1
            cache[key] = iou
            return iou

        best_iou = _eval_iso(best_az, best_el, best_lens)
        base_iou = best_iou
        # Coarse multi-start along realistic studio angles on BOTH sides (port and starboard), interleaved so a
        # tight budget still covers both. A left/right-symmetric object gives mirror-image silhouettes from +az
        # and -az, so the side can only be told apart near the optimum: deciding it from one render at the
        # starting guess flips with render noise. Rear quarters stay out: silhouette IoU alone can prefer them
        # for a model that only roughly matches, and the render then shows the object from behind.
        sgn = -1.0 if best_az < 0 else 1.0
        coarse = ((46.0, 28.0, 58.0), (44.0, 35.0, 62.0), (54.0, 30.0, 62.0), (38.0, 34.0, 52.0),
                  (52.0, 36.0, 68.0), (36.0, 26.0, 58.0), (48.0, 22.0, 56.0), (58.0, 26.0, 72.0))
        for g_az, g_el, g_ln in coarse:
            for side in (sgn, -sgn):
                if eval_count >= max_evals - 12:
                    break
                sc = _eval_iso(side * g_az, g_el, g_ln)
                if sc > best_iou + 0.08:
                    best_az, best_el, best_lens, best_iou = side * g_az, g_el, g_ln, sc

        bounds = {
            "az": (best_az - 18.0, best_az + 18.0),
            "el": (max(10.0, best_el - 16.0), min(52.0, best_el + 16.0)),
            "lens": (38.0, 110.0),
        }
        for d_az, d_el, d_ln in ((5.0, 4.5, 14.0), (2.2, 2.0, 6.0), (1.0, 1.0, 3.0)):
            if eval_count >= max_evals:
                break
            st_az, st_el, st_ln = best_az, best_el, best_lens
            improved = False
            for axis, step in (("az", d_az), ("el", d_el), ("lens", d_ln)):
                if eval_count >= max_evals:
                    break
                for sign in (1.0, -1.0):
                    if eval_count >= max_evals:
                        break
                    c_az, c_el, c_ln = best_az, best_el, best_lens
                    if axis == "az":
                        c_az = max(bounds["az"][0], min(bounds["az"][1], best_az + sign * step))
                    elif axis == "el":
                        c_el = max(bounds["el"][0], min(bounds["el"][1], best_el + sign * step))
                    else:
                        c_ln = max(bounds["lens"][0], min(bounds["lens"][1], best_lens + sign * step))
                    sc = _eval_iso(c_az, c_el, c_ln)
                    if sc > best_iou + 0.08:
                        best_az, best_el, best_lens, best_iou = c_az, c_el, c_ln, sc
                        improved = True
                        break
            if improved and eval_count < max_evals:
                p_az = max(bounds["az"][0], min(bounds["az"][1], best_az + 0.8 * (best_az - st_az)))
                p_el = max(bounds["el"][0], min(bounds["el"][1], best_el + 0.8 * (best_el - st_el)))
                p_ln = max(bounds["lens"][0], min(bounds["lens"][1], best_lens + 0.8 * (best_lens - st_ln)))
                sc = _eval_iso(p_az, p_el, p_ln)
                if sc > best_iou + 0.08:
                    best_az, best_el, best_lens, best_iou = p_az, p_el, p_ln, sc

        # Fast 1D exact frontElevationDeg polish against mask_front (~0.3s, 6-8 evals!)
        best_front_el = init_front_el
        best_front_iou = None
        if ref_front is not None and int(ref_front.sum()) >= 32:
            cam_data.type = "ORTHO"
            cam_data.ortho_scale = _ortho_scale_for_view("front", meshes, 256, 192, 1.30, span)
            f_cache: dict[float, float] = {}

            def _eval_front(fe_deg: float) -> float:
                fk = round(fe_deg, 2)
                if fk in f_cache:
                    return f_cache[fk]
                el_f = math.radians(fe_deg)
                dist_f = span * 2.2
                cam.location = center + Vector((0.0, -dist_f * math.cos(el_f), dist_f * math.sin(el_f)))
                cam.rotation_euler = _look_at_euler(cam.location, center)
                scene.render.filepath = str(tmp_png)
                bpy.ops.render.render(write_still=True)
                img = bpy.data.images.load(str(tmp_png), check_existing=False)
                try:
                    iw, ih = img.size[0], img.size[1]
                    if iw <= 0 or ih <= 0:
                        return 0.0
                    px = np.empty(iw * ih * 4, dtype=np.float32)
                    img.pixels.foreach_get(px)
                    px = px.reshape((ih, iw, 4))
                finally:
                    bpy.data.images.remove(img, do_unlink=True)
                o_m = _fit_alpha_mask(px[::-1, :, 3], size=sz)
                iou = float(int((ref_front & o_m).sum())) / max(1, int((ref_front | o_m).sum())) * 100.0
                f_cache[fk] = iou
                return iou

            best_front_iou = _eval_front(best_front_el)
            for cand_fe in (0.0, 4.0, 8.0, 12.0, 16.0):
                sc_f = _eval_front(cand_fe)
                if sc_f > best_front_iou + 0.05:
                    best_front_el, best_front_iou = cand_fe, sc_f
            for fstep in (2.0, 0.8):
                for sgn_f in (1.0, -1.0):
                    cand_fe = max(0.0, min(20.0, best_front_el + sgn_f * fstep))
                    sc_f = _eval_front(cand_fe)
                    if sc_f > best_front_iou + 0.05:
                        best_front_el, best_front_iou = cand_fe, sc_f
                        break
    finally:
        _cleanup_studio_rig(scene)
        scene.world = saved_cycles["world"]
        scene.camera = saved_cycles["camera"]
        scene.render.engine = saved_cycles["engine"]
        scene.cycles.device = saved_cycles["device"]
        scene.render.film_transparent = saved_cycles["film_transparent"]
        scene.render.image_settings.file_format = saved_cycles["file_format"]
        scene.render.image_settings.color_mode = saved_cycles["color_mode"]
        scene.render.image_settings.compression = saved_cycles["compression"]
        scene.view_settings.view_transform = saved_cycles["view_transform"]
        scene.cycles.samples = saved_cycles["samples"]
        scene.cycles.max_bounces = saved_cycles["max_bounces"]
        scene.cycles.diffuse_bounces = saved_cycles["diffuse_bounces"]
        scene.cycles.glossy_bounces = saved_cycles["glossy_bounces"]
        scene.cycles.transmission_bounces = saved_cycles["transmission_bounces"]
        scene.cycles.use_denoising = saved_cycles["use_denoising"]
        scene.cycles.use_adaptive_sampling = saved_cycles["use_adaptive_sampling"]
        scene.cycles.seed = saved_cycles["seed"]
        scene.cycles.use_animated_seed = saved_cycles["use_animated_seed"]
        scene.render.resolution_x = saved_cycles["res_x"]
        scene.render.resolution_y = saved_cycles["res_y"]
        try:
            if tmp_png.is_file():
                tmp_png.unlink()
        except OSError:
            pass

    out_fit = {
        "ok": True,
        "isoAzimuthDeg": round(best_az, 1),
        "isoElevationDeg": round(best_el, 1),
        "isoLens": round(best_lens, 1),
        "distanceMult": round(fit_distance(math.radians(best_az), math.radians(best_el), best_lens)/span, 4),
        "baselineIoU": round(base_iou, 2),
        "bestIoU": round(best_iou, 2),
        "improvement": round(best_iou - base_iou, 2),
        "evalCount": eval_count,
        "elapsedSec": round(time.monotonic() - t0, 2),
    }
    if best_front_iou is not None:
        out_fit["frontElevationDeg"] = round(best_front_el, 1)
        out_fit["frontBestIoU"] = round(best_front_iou, 2)
    return out_fit


def _shots_dir_path() -> Path:
    return Path(REQ.get("shots_dir") or (BLEND_PATH.parent / "_shots"))


def _apply_iso_fit_to_shots(shots: list[dict], iso_fit: dict | None) -> list[dict]:
    if not shots or not isinstance(iso_fit, dict) or not iso_fit.get("ok"):
        return shots
    updated = []
    for sh in shots:
        if isinstance(sh, dict):
            pr = str(sh.get("preset") or "").lower()
            nm = str(sh.get("name") or "").lower()
            if pr == "iso" or nm == "iso":
                sh = dict(sh)
                sh["azimuth_deg"] = iso_fit["isoAzimuthDeg"]
                sh["elevation_deg"] = iso_fit["isoElevationDeg"]
                sh["lens"] = iso_fit["isoLens"]
                if iso_fit.get("distanceMult") is not None:
                    sh["distance_mult"] = iso_fit["distanceMult"]
            elif (pr == "front" or nm == "front") and iso_fit.get("frontElevationDeg") is not None:
                sh = dict(sh)
                sh["elevation_deg"] = iso_fit["frontElevationDeg"]
        updated.append(sh)
    return updated


def _apply_iso_fit_to_triview(proj_spec: dict | None, iso_fit: dict | None) -> dict | None:
    if not isinstance(proj_spec, dict) or not isinstance(iso_fit, dict) or not iso_fit.get("ok"):
        return proj_spec
    out = dict(proj_spec)
    out["isoCamera"] = {
        "isoAzimuthDeg": iso_fit["isoAzimuthDeg"],
        "isoElevationDeg": iso_fit["isoElevationDeg"],
        "isoLens": iso_fit["isoLens"],
        "distanceMult": iso_fit.get("distanceMult", round(1.82 * (float(iso_fit["isoLens"]) / 45.0), 3)),
    }
    if iso_fit.get("frontElevationDeg") is not None:
        out["frontElevationDeg"] = iso_fit["frontElevationDeg"]
    return out


def _import_and_align_base_glb(base_spec: dict | None, work_dir: Path) -> dict:
    """Import an external GLB into the Blender session pipeline.

    1. Imports GLB cleanly, flattens parent transforms, strips stray cameras/lights/empties & tiny loose islands.
    2. Normalizes scale to required `targetLength`, centered at X=Y=0, resting on `zOrigin`.
       If `forwardAxis` ('-y'|'+y'|'+x'|'-x') is provided, rotates that axis to canonical -Y.
    3. If `autoAlign=True` and `bundleNpzPath` is present:
       - When `forwardAxis` is not set, tests the 4 canonical yaw headings (0/90/180/270 deg) via 1-sample
         `film_transparent` Cycles renders against `mask_top + mask_side + mask_front`.
       - Runs fast 6-DOF Hooke-Jeeves fine registration (pitch rx, roll ry, yaw rz, aspect sx/sy/sz) directly against
         the 3-view ortho reference masks before baking transforms into mesh data.
    4. If `hardsurfaceRefine=True`: optional bilateral X-symmetry (`symmetryX=True`), welds seam doubles,
       recalculates outward normals, and applies crisp angle-based smooth/weighted shading while preserving UVs/PBR.
    """
    import time
    import numpy as np

    t0 = time.monotonic()
    if not isinstance(base_spec, dict):
        return {"imported": False}
    glb_p = Path(str(base_spec.get("baseGlbPath") or ""))
    if not glb_p.is_file():
        raise FileNotFoundError(f"Base GLB not found: {glb_p}")

    if "shipLen" in base_spec:
        raise ValueError("base_glb_spec uses disallowed 'shipLen'; pass explicit 'targetLength'")
    raw_target_len = base_spec.get("targetLength")
    if raw_target_len is None or float(raw_target_len) <= 0.0:
        raise ValueError("base_glb_spec requires positive 'targetLength'")
    target_len = max(0.05, float(raw_target_len))

    raw_fwd = base_spec.get("forwardAxis")
    forward_axis: str | None = None
    forward_yaw_deg = 0.0
    if raw_fwd is not None and str(raw_fwd).strip():
        fwd_norm = str(raw_fwd).strip().lower()
        fwd_yaw_map = {"-y": 0.0, "+y": 180.0, "+x": -90.0, "-x": 90.0}
        if fwd_norm not in fwd_yaw_map:
            raise ValueError(f"base_glb_spec.forwardAxis must be one of ('-y', '+y', '+x', '-x'), got {raw_fwd!r}")
        forward_axis = fwd_norm
        forward_yaw_deg = fwd_yaw_map[fwd_norm]

    z_origin = float(base_spec.get("zOrigin", 0.0))
    auto_align = bool(base_spec.get("autoAlign", True))
    hs_refine = bool(base_spec.get("hardsurfaceRefine", True))
    sym_x = bool(base_spec.get("symmetryX", False))
    sym_keep = str(base_spec.get("symmetryKeepSide", "+x")).lower()

    bpy.ops.import_scene.gltf(filepath=str(glb_p))
    bpy.context.view_layer.update()

    # Flatten hierarchy: preserve exact world matrix on every mesh, then strip cameras/lights/empties
    imported_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.startswith("__")]
    for o in imported_meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(bpy.context.scene.objects):
        if o.type in ("CAMERA", "LIGHT", "EMPTY") and not o.name.startswith("__"):
            bpy.data.objects.remove(o, do_unlink=True)
    if not imported_meshes:
        return {"imported": False, "error": "No mesh objects found in base GLB"}

    # Apply transforms cleanly & strip tiny floating debris islands (<0.4% of total faces)
    removed_debris = 0
    bpy.ops.object.select_all(action="DESELECT")
    for o in imported_meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        try:
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        except Exception:
            pass
        o.select_set(False)
        if hs_refine and len(o.data.polygons) > 200:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bm.faces.ensure_lookup_table()
            visited = set()
            islands: list[list[Any]] = []
            for f in bm.faces:
                if f.index in visited:
                    continue
                stack = [f]
                visited.add(f.index)
                comp = []
                while stack:
                    cf = stack.pop()
                    comp.append(cf)
                    for e in cf.edges:
                        for nf in e.link_faces:
                            if nf.index not in visited:
                                visited.add(nf.index)
                                stack.append(nf)
                islands.append(comp)
            if len(islands) > 1:
                max_sz = max(len(c) for c in islands)
                min_keep = max(8, int(max_sz * 0.004))
                drop_faces = [f for c in islands if len(c) < min_keep for f in c]
                if drop_faces:
                    bmesh.ops.delete(bm, geom=drop_faces, context="FACES")
                    removed_debris += len(drop_faces)
                    bm.to_mesh(o.data)
                    o.data.update()
            bm.free()

    def _normalize_to_canonical(objs: list[bpy.types.Object], align_long_y: bool = False):
        mn, mx = _world_bounds(objs)
        sx, sy, sz = mx.x - mn.x, mx.y - mn.y, mx.z - mn.z
        ctr = 0.5 * (mn + mx)
        if align_long_y and sx > sy * 1.05:
            # Rotate +90 deg around Z so longest horizontal dimension runs along Y
            rm = Matrix.Rotation(math.pi / 2.0, 4, "Z")
            for o in objs:
                o.matrix_world = Matrix.Translation(ctr) @ rm @ Matrix.Translation(-ctr) @ o.matrix_world
            bpy.context.view_layer.update()
            mn, mx = _world_bounds(objs)
            sx, sy, sz = mx.x - mn.x, mx.y - mn.y, mx.z - mn.z
            ctr = 0.5 * (mn + mx)
        scale_f = target_len / max(1e-4, max(sx, sy, sz))
        for o in objs:
            sm = Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0))
            o.matrix_world = sm @ Matrix.Translation(-ctr) @ o.matrix_world
        bpy.context.view_layer.update()
        mn2, mx2 = _world_bounds(objs)
        shift = Vector((-0.5 * (mn2.x + mx2.x), -0.5 * (mn2.y + mx2.y), z_origin - mn2.z))
        for o in objs:
            o.matrix_world = Matrix.Translation(shift) @ o.matrix_world
        bpy.context.view_layer.update()
        return scale_f

    if forward_axis is not None and abs(forward_yaw_deg) > 1e-6:
        mn_f, mx_f = _world_bounds(imported_meshes)
        ctr_f = 0.5 * (mn_f + mx_f)
        rm_f = Matrix.Rotation(math.radians(forward_yaw_deg), 4, "Z")
        for o in imported_meshes:
            o.matrix_world = Matrix.Translation(ctr_f) @ rm_f @ Matrix.Translation(-ctr_f) @ o.matrix_world
        bpy.context.view_layer.update()

    norm_scale = _normalize_to_canonical(imported_meshes, align_long_y=bool(base_spec.get("alignLongY", False)))
    # targetLength is only the working size. Exports go back to the size the caller asked for (exportLength,
    # the object's real longest dimension in metres) or, without one, to the base model's own size.
    export_len = base_spec.get("exportLength")
    export_scale = float(export_len) / target_len if export_len else 1.0 / norm_scale
    bpy.context.scene[EXPORT_SCALE_KEY] = export_scale

    align_info: dict[str, Any] = {"ran": False}
    bundle_p = Path(str(base_spec.get("bundleNpzPath") or ""))
    if auto_align and bundle_p.is_file():
        with np.load(bundle_p) as ref_npz:
            ref_masks = {k: (ref_npz[f"mask_{k}"] > 0).copy() for k in ("top", "side", "front") if f"mask_{k}" in ref_npz.files}
        if len(ref_masks) == 3:
            sz_m = int(ref_masks["top"].shape[0])
            front_el = float((base_spec.get("cameraAngles") or {}).get("frontElevationDeg", 0.0))
            work_dir.mkdir(parents=True, exist_ok=True)
            tmp_png = work_dir / "_basealign_frame.png"
            scene = bpy.context.scene
            saved_cycles = {
                "engine": scene.render.engine,
                "device": scene.cycles.device,
                "world": scene.world,
                "camera": scene.camera,
                "film_transparent": scene.render.film_transparent,
                "file_format": scene.render.image_settings.file_format,
                "color_mode": scene.render.image_settings.color_mode,
                "compression": scene.render.image_settings.compression,
                "view_transform": scene.view_settings.view_transform,
                "samples": scene.cycles.samples,
                "max_bounces": scene.cycles.max_bounces,
                "diffuse_bounces": scene.cycles.diffuse_bounces,
                "glossy_bounces": scene.cycles.glossy_bounces,
                "transmission_bounces": scene.cycles.transmission_bounces,
                "use_denoising": scene.cycles.use_denoising,
                "use_adaptive_sampling": scene.cycles.use_adaptive_sampling,
                "seed": scene.cycles.seed,
                "use_animated_seed": scene.cycles.use_animated_seed,
                "res_x": scene.render.resolution_x,
                "res_y": scene.render.resolution_y,
            }
            base_mw = {o.name: o.matrix_world.copy() for o in imported_meshes}
            mn0, mx0 = _world_bounds(imported_meshes)
            piv0 = 0.5 * (mn0 + mx0)

            def _fit_alpha(alpha_2d: "np.ndarray", size: int) -> "np.ndarray":
                m = alpha_2d > 0.5
                ys, xs = np.where(m)
                if xs.size < 16:
                    return np.zeros((size, size), dtype=bool)
                x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
                cm = m[y0:y1, x0:x1]
                ch, cw = cm.shape
                pad = max(8, size // 20)
                avail = max(8, size - 2 * pad)
                sc = min(avail / max(1, cw), avail / max(1, ch))
                nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
                iy = np.clip((np.arange(nh) * (ch / float(nh))).astype(np.int32), 0, ch - 1)
                ix = np.clip((np.arange(nw) * (cw / float(nw))).astype(np.int32), 0, cw - 1)
                out_m = np.zeros((size, size), dtype=bool)
                oy, ox = (size - nh) // 2, (size - nw) // 2
                out_m[oy:oy + nh, ox:ox + nw] = cm[iy[:, None], ix[None, :]]
                return out_m

            try:
                center0, span0 = _resolve_target_bounds("all", imported_meshes)
                cam, cam_data = _setup_studio_lighting_and_cam(scene, center0, span0, samples=1)
                scene.render.engine = "CYCLES"
                scene.cycles.device = "CPU"
                scene.cycles.samples = 1
                scene.cycles.max_bounces = 0
                scene.cycles.diffuse_bounces = 0
                scene.cycles.glossy_bounces = 0
                scene.cycles.transmission_bounces = 0
                scene.cycles.use_denoising = False
                scene.cycles.use_adaptive_sampling = False
                scene.cycles.seed = 0
                scene.cycles.use_animated_seed = False
                scene.render.resolution_x = 256
                scene.render.resolution_y = 192
                scene.render.film_transparent = True
                scene.render.image_settings.file_format = "PNG"
                scene.render.image_settings.color_mode = "RGBA"
                scene.render.image_settings.compression = 0
                cam_data.type = "ORTHO"

                def _apply_pose(rx_d: float, ry_d: float, rz_d: float, sx_f: float, sy_f: float, sz_f: float):
                    rm = Euler((math.radians(rx_d), math.radians(ry_d), math.radians(rz_d)), "XYZ").to_matrix().to_4x4()
                    sm = Matrix.Diagonal((sx_f, sy_f, sz_f, 1.0))
                    t_mat = Matrix.Translation(piv0) @ sm @ rm @ Matrix.Translation(-piv0)
                    for o in imported_meshes:
                        o.matrix_world = t_mat @ base_mw[o.name]
                    bpy.context.view_layer.update()

                eval_cache: dict[tuple[float, ...], float] = {}

                def _eval_3v(rx_d: float, ry_d: float, rz_d: float, sx_f: float, sy_f: float, sz_f: float) -> float:
                    key = (round(rx_d, 2), round(ry_d, 2), round(rz_d, 2), round(sx_f, 4), round(sy_f, 4), round(sz_f, 4))
                    if key in eval_cache:
                        return eval_cache[key]
                    _apply_pose(rx_d, ry_d, rz_d, sx_f, sy_f, sz_f)
                    ctr_c, sp_c = _resolve_target_bounds("all", imported_meshes)
                    ious = []
                    for vk in ("top", "side", "front"):
                        if vk == "top":
                            cam.location = ctr_c + Vector((0.0, 0.0, sp_c * 2.2))
                            cam.rotation_euler = Euler((0.0, 0.0, math.pi / 2.0), "XYZ")
                            cam_data.ortho_scale = _ortho_scale_for_view("top", imported_meshes, 256, 192, 1.32, sp_c)
                        elif vk == "side":
                            cam.location = ctr_c + Vector((sp_c * 2.2, 0.0, 0.0))
                            cam.rotation_euler = _look_at_euler(cam.location, ctr_c)
                            cam_data.ortho_scale = _ortho_scale_for_view("side", imported_meshes, 256, 192, 1.28, sp_c)
                        else:
                            er = math.radians(front_el)
                            df = sp_c * 2.2
                            cam.location = ctr_c + Vector((0.0, -df * math.cos(er), df * math.sin(er)))
                            cam.rotation_euler = _look_at_euler(cam.location, ctr_c)
                            cam_data.ortho_scale = _ortho_scale_for_view("front", imported_meshes, 256, 192, 1.30, sp_c)
                        scene.render.filepath = str(tmp_png)
                        bpy.ops.render.render(write_still=True)
                        img = bpy.data.images.load(str(tmp_png), check_existing=False)
                        try:
                            iw, ih = img.size[0], img.size[1]
                            if iw <= 0 or ih <= 0:
                                continue
                            px = np.empty(iw * ih * 4, dtype=np.float32)
                            img.pixels.foreach_get(px)
                            px = px.reshape((ih, iw, 4))
                        finally:
                            bpy.data.images.remove(img, do_unlink=True)
                        om = _fit_alpha(px[::-1, :, 3], sz_m)
                        rm_v = ref_masks[vk]
                        ious.append(float(int((rm_v & om).sum())) / max(1, int((rm_v | om).sum())) * 100.0)
                    if len(ious) == 3:
                        # Balance TOP / SIDE / FRONT equally with stronger FRONT weight & anti-flattening guard!
                        t_iou, s_iou, f_iou = ious[0], ious[1], ious[2]
                        flat_pen = max(0.0, (t_iou - f_iou) - 6.0) * 0.35
                        sc = 0.30 * t_iou + 0.35 * s_iou + 0.35 * f_iou - flat_pen
                    else:
                        sc = float(np.mean(ious)) if ious else 0.0
                    eval_cache[key] = sc
                    return sc

                # Pass A: if caller did not specify forwardAxis, test the 4 canonical yaw headings (0/90/180/270 deg)
                if forward_axis is not None:
                    best_yaw = 0.0
                    best_sc = _eval_3v(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
                else:
                    best_yaw = 0.0
                    best_sc = -1.0
                    for cand_yaw in (0.0, 180.0, 90.0, 270.0):
                        sc = _eval_3v(0.0, 0.0, cand_yaw, 1.0, 1.0, 1.0)
                        if sc > best_sc:
                            best_sc, best_yaw = sc, cand_yaw
                base_sc = best_sc

                # Pass B: 6-DOF fine pose (rx, ry, rz) & aspect (sx, sy, sz) + coupled (sx, sz) Hooke-Jeeves polish!
                pose = [0.0, 0.0, best_yaw, 1.0, 1.0, 1.0]
                bnds = [(-14.0, 14.0), (-8.0, 8.0), (best_yaw - 10.0, best_yaw + 10.0), (0.78, 1.24), (0.82, 1.20), (0.76, 1.38)]
                steps_list = [(4.0, 2.5, 3.0, 0.08, 0.06, 0.10), (1.5, 1.0, 1.2, 0.03, 0.025, 0.04)]
                for steps in steps_list:
                    for ai in range(6):
                        st = steps[ai]
                        for sgn in (1.0, -1.0):
                            cand = list(pose)
                            cand[ai] = max(bnds[ai][0], min(bnds[ai][1], pose[ai] + sgn * st))
                            sc = _eval_3v(*cand)
                            if sc > best_sc + 0.08:
                                best_sc, pose = sc, cand
                                break
                    # Coupled (sx, sz) joint scale move prevents widening X while flattening FRONT Z!
                    for ds_joint in (steps[3], -steps[3]):
                        cand = list(pose)
                        cand[3] = max(bnds[3][0], min(bnds[3][1], pose[3] + ds_joint))
                        cand[5] = max(bnds[5][0], min(bnds[5][1], pose[5] + ds_joint))
                        sc = _eval_3v(*cand)
                        if sc > best_sc + 0.08:
                            best_sc, pose = sc, cand
                            break
                _apply_pose(*pose)
                align_info = {
                    "ran": True,
                    "selectedHeadingDeg": best_yaw,
                    "baselineIoU": round(base_sc, 2),
                    "alignedIoU": round(best_sc, 2),
                    "improvementPct": round(best_sc - base_sc, 2),
                    "pose": {"rxDeg": round(pose[0], 2), "ryDeg": round(pose[1], 2), "rzDeg": round(pose[2], 2), "sx": round(pose[3], 4), "sy": round(pose[4], 4), "sz": round(pose[5], 4)},
                    "evalCount": len(eval_cache),
                }
            finally:
                _cleanup_studio_rig(scene)
                scene.world = saved_cycles["world"]
                scene.camera = saved_cycles["camera"]
                scene.render.engine = saved_cycles["engine"]
                scene.cycles.device = saved_cycles["device"]
                scene.render.film_transparent = saved_cycles["film_transparent"]
                scene.render.image_settings.file_format = saved_cycles["file_format"]
                scene.render.image_settings.color_mode = saved_cycles["color_mode"]
                scene.render.image_settings.compression = saved_cycles["compression"]
                scene.view_settings.view_transform = saved_cycles["view_transform"]
                scene.cycles.samples = saved_cycles["samples"]
                scene.cycles.max_bounces = saved_cycles["max_bounces"]
                scene.cycles.diffuse_bounces = saved_cycles["diffuse_bounces"]
                scene.cycles.glossy_bounces = saved_cycles["glossy_bounces"]
                scene.cycles.transmission_bounces = saved_cycles["transmission_bounces"]
                scene.cycles.use_denoising = saved_cycles["use_denoising"]
                scene.cycles.use_adaptive_sampling = saved_cycles["use_adaptive_sampling"]
                scene.cycles.seed = saved_cycles["seed"]
                scene.cycles.use_animated_seed = saved_cycles["use_animated_seed"]
                scene.render.resolution_x = saved_cycles["res_x"]
                scene.render.resolution_y = saved_cycles["res_y"]
                try:
                    if tmp_png.is_file():
                        tmp_png.unlink()
                except OSError:
                    pass

        # Re-normalize exact length & origin after alignment and bake transforms cleanly into vertices!
        _normalize_to_canonical(imported_meshes, align_long_y=False)

    bpy.ops.object.select_all(action="DESELECT")
    for o in imported_meshes:
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        try:
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        except Exception:
            pass
        o.select_set(False)

    # Optional Hard-Surface Refinement (bilateral X symmetry if requested + weld + outward normals + crisp shading)
    if hs_refine:
        for o in imported_meshes:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.00015)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(o.data)
            bm.free()
            o.data.update()
            if sym_x:
                bpy.context.view_layer.objects.active = o
                o.select_set(True)
                try:
                    bpy.ops.object.mode_set(mode="EDIT")
                    bpy.ops.mesh.select_all(action="SELECT")
                    bpy.ops.mesh.bisect(
                        plane_co=(0.0, 0.0, 0.0),
                        plane_no=(1.0, 0.0, 0.0),
                        clear_inner=(sym_keep != "-x"),
                        clear_outer=(sym_keep == "-x"),
                    )
                    bpy.ops.object.mode_set(mode="OBJECT")
                    mm = o.modifiers.new("SymMirrorX", "MIRROR")
                    mm.use_axis = (True, False, False)
                    mm.use_bisect_axis = (False, False, False)
                    mm.use_clip = True
                    mm.merge_threshold = 0.002
                    bpy.ops.object.modifier_apply(modifier=mm.name)
                except Exception:
                    try:
                        bpy.ops.object.mode_set(mode="OBJECT")
                    except Exception:
                        pass
                o.select_set(False)
            for p in o.data.polygons:
                p.use_smooth = True
            wn = o.modifiers.new("HS_WeightedNormal", "WEIGHTED_NORMAL")
            wn.keep_sharp = True

    pbr_norm_info = None
    if bool(base_spec.get("dechromePbr", False)):
        pbr_norm_info = _apply_native_pbr_calibration(
            {
                "enabled": True,
                "dechrome": True,
                "metallicScale": float(base_spec.get("metallicScale", 0.36)),
                "metallicMax": float(base_spec.get("metallicMax", 0.34)),
                "roughnessMin": float(base_spec.get("roughnessMin", 0.42)),
                "saturationBoost": float(base_spec.get("saturationBoost", 1.12)),
                "albedoGain": float(base_spec.get("albedoGain", 1.0)),
            }
        )

    bpy.context.view_layer.update()
    total_tris = sum(sum(max(1, len(p.vertices) - 2) for p in o.data.polygons) for o in imported_meshes)
    return {
        "imported": True,
        "baseGlbPath": str(glb_p),
        "meshCount": len(imported_meshes),
        "triangles": total_tris,
        "removedDebrisFaces": removed_debris,
        "symmetryApplied": sym_x,
        "workingLength": target_len,
        "exportScale": round(export_scale, 6),
        "alignment": align_info,
        "pbrNormalization": pbr_norm_info,
        "elapsedSec": round(time.monotonic() - t0, 2),
    }


_SILHOUETTE_CHANGING_MODIFIERS = {"MIRROR", "ARRAY", "SCREW", "BOOLEAN", "NODES"}


def _export_diff_geo(out_npz_p: Path, protect_rigid: bool = False) -> dict:
    """Export all scene mesh vertices (world-space) + rigid/semantic masks for GPU Differentiable Geometry."""
    import numpy as np

    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"ok": False, "error": "No scene meshes to export"}

    is_multi = len(meshes) > 1
    # Purely geometric rigid-detail protection: small attachments (< 3% of largest bbox) or explicit `as_deform_role="rigid"`
    vols_dg = {}
    for o_d in meshes:
        omn_d, omx_d = _world_bounds([o_d])
        vols_dg[o_d.name] = max(0.0, (omx_d.x - omn_d.x) * (omx_d.y - omn_d.y) * (omx_d.z - omn_d.z))
    max_vol_dg = max(vols_dg.values(), default=1.0)
    verts_chunks: list[np.ndarray] = []
    rigid_chunks: list[np.ndarray] = []
    accent_chunks: list[np.ndarray] = []
    face_chunks: list[np.ndarray] = []
    sil_mod_objs: list[dict] = []
    slices: list[dict] = []
    cursor = 0

    for o in meshes:
        if o.data.users > 1:
            o.data = o.data.copy()
        n_v = len(o.data.vertices)
        if n_v == 0:
            continue
        co = np.empty(n_v * 3, dtype=np.float64)
        o.data.vertices.foreach_get("co", co)
        co = co.reshape((n_v, 3))
        mw = np.array(o.matrix_world, dtype=np.float64)
        w_co = (co @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32)

        is_rigid = bool(
            protect_rigid
            and is_multi
            and (
                str(o.get("as_deform_role") or "").lower() == "rigid"
                or vols_dg.get(o.name, 0.0) < 0.03 * max_vol_dg
            )
        )
        rm = np.full(n_v, is_rigid, dtype=bool)

        # Detect universal chromatic accent vertices via material saturation (ANY hue: red/gold/green/blue/violet!)
        am = np.zeros(n_v, dtype=bool)
        accent_slots = set()
        for si, sl in enumerate(o.material_slots):
            mat = sl.material
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and not bsdf.inputs["Base Color"].is_linked:
                c = bsdf.inputs["Base Color"].default_value
                mx_v = max(float(c[0]), float(c[1]), float(c[2]))
                mn_v = min(float(c[0]), float(c[1]), float(c[2]))
                if mx_v > 0.10 and (mx_v - mn_v) / max(1e-5, mx_v) >= 0.24:
                    accent_slots.add(si)
            else:
                # Check any ColorRamp node for saturated chromatic color stops
                for nd in mat.node_tree.nodes:
                    if nd.type == "VALTORGB" and nd.name != "RoughnessRamp":
                        for el in nd.color_ramp.elements:
                            c = el.color
                            mx_v = max(float(c[0]), float(c[1]), float(c[2]))
                            mn_v = min(float(c[0]), float(c[1]), float(c[2]))
                            if mx_v > 0.12 and (mx_v - mn_v) / max(1e-5, mx_v) >= 0.28:
                                accent_slots.add(si)
                                break
        if accent_slots:
            for poly in o.data.polygons:
                if poly.material_index in accent_slots:
                    for vi in poly.vertices:
                        am[vi] = True

        # Triangles over the same base vertices (silhouette_fit needs topology; gpu_diff_opt ignores them)
        o.data.calc_loop_triangles()
        tri = np.empty(len(o.data.loop_triangles) * 3, dtype=np.int64)
        o.data.loop_triangles.foreach_get("vertices", tri)
        face_chunks.append(tri.reshape(-1, 3) + cursor)

        verts_chunks.append(w_co)
        rigid_chunks.append(rm)
        accent_chunks.append(am)
        sil_mods = [m.type for m in o.modifiers if m.show_render and m.type in _SILHOUETTE_CHANGING_MODIFIERS]
        if sil_mods:
            sil_mod_objs.append({"name": o.name, "modifiers": sil_mods})
        slices.append({"name": o.name, "start": cursor, "count": n_v})
        cursor += n_v

    if not verts_chunks:
        return {"ok": False, "error": "Zero vertices in scene"}

    all_v = np.concatenate(verts_chunks, axis=0)
    all_r = np.concatenate(rigid_chunks, axis=0)
    all_a = np.concatenate(accent_chunks, axis=0)
    all_f = np.concatenate(face_chunks, axis=0).astype(np.int32) if face_chunks else np.zeros((0, 3), dtype=np.int32)
    out_npz_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_p, verts=all_v, rigid_mask=all_r, accent_mask=all_a, faces=all_f)
    return {
        "ok": True,
        "meshNpz": str(out_npz_p),
        "vertices": int(all_v.shape[0]),
        "triangles": int(all_f.shape[0]),
        # objects whose rendered silhouette is not their base mesh (mirror/array/boolean/...): exported verts are pre-modifier
        "silhouetteModifiers": sil_mod_objs,
        "accentVertices": int(all_a.sum()),
        "rigidVertices": int(all_r.sum()),
        "slices": slices,
    }


def _apply_diff_geo(verts_npz_p: Path, slices: list[dict]) -> dict:
    """Apply GPU-refined world-space vertices cleanly back into scene meshes (preserving UVs/materials/modifiers!)."""
    import numpy as np

    if not verts_npz_p.is_file():
        return {"ok": False, "error": f"Refined verts NPZ not found: {verts_npz_p}"}
    with np.load(verts_npz_p) as npz:
        all_v = npz["verts"].astype(np.float64).copy()

    updated_meshes = 0
    total_verts = 0
    for sl in (slices or []):
        obj = bpy.data.objects.get(str(sl.get("name") or ""))
        if obj is None or obj.type != "MESH":
            continue
        s0 = int(sl["start"])
        cnt = int(sl["count"])
        if len(obj.data.vertices) != cnt or s0 + cnt > len(all_v):
            continue
        mw = obj.matrix_world
        if abs(mw.determinant()) < 1e-10:
            continue
        inv_mw = np.array(mw.inverted(), dtype=np.float64)
        w_sub = all_v[s0 : s0 + cnt]
        loc_sub = (w_sub @ inv_mw[:3, :3].T + inv_mw[:3, 3]).astype(np.float32)
        obj.data.vertices.foreach_set("co", loc_sub.ravel())
        obj.data.update()
        updated_meshes += 1
        total_verts += cnt

    bpy.context.view_layer.update()
    return {"ok": updated_meshes > 0, "updatedMeshes": updated_meshes, "updatedVertices": total_verts}


def _is_emissive_or_transparent(mat: bpy.types.Material | None) -> bool:
    if not mat or not mat.use_nodes or not mat.node_tree:
        return False
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return False
    em_s = bsdf.inputs.get("Emission Strength")
    tr_s = bsdf.inputs.get("Transmission Weight")
    al_s = bsdf.inputs.get("Alpha")
    return bool(
        (em_s and not em_s.is_linked and float(em_s.default_value) > 0.4)
        or (tr_s and not tr_s.is_linked and float(tr_s.default_value) > 0.25)
        or (al_s and not al_s.is_linked and float(al_s.default_value) < 0.85)
    )


def _ensure_opt_uv_atlas(meshes: list[bpy.types.Object]) -> tuple[str, bool]:
    """Ensure every opaque scene mesh has a clean non-overlapping UV layer for Inverse-PBR optimization.
    - Single mesh with existing UV (e.g. Tripo GLB): reuses its clean native UV layer directly!
    - Multi-mesh Pure Blender assembly: builds/refreshes packed non-overlapping `__OptUV` atlas!
    """
    if len(meshes) == 1 and len(meshes[0].data.uv_layers) > 0:
        uv_name = meshes[0].data.uv_layers.active.name if meshes[0].data.uv_layers.active else meshes[0].data.uv_layers[0].name
        return uv_name, False

    opt_name = "__OptUV"
    need_pack = any(opt_name not in o.data.uv_layers for o in meshes)
    for o in meshes:
        if opt_name not in o.data.uv_layers:
            o.data.uv_layers.new(name=opt_name)
        o.data.uv_layers.active = o.data.uv_layers[opt_name]
    if need_pack:
        bpy.ops.object.select_all(action="DESELECT")
        valid_m = [o for o in meshes if len(o.data.polygons) > 0]
        if valid_m:
            for o in valid_m:
                o.select_set(True)
            bpy.context.view_layer.objects.active = valid_m[0]
            try:
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.016, scale_to_bounds=False)
                bpy.ops.uv.pack_islands(margin=0.016, rotate=True)
            finally:
                try:
                    bpy.ops.object.mode_set(mode="OBJECT")
                except Exception:
                    pass
            bpy.ops.object.select_all(action="DESELECT")
    return opt_name, True


def _find_upstream_image_for_socket(sock) -> bpy.types.Image | None:
    """Walk upstream shader links (up to depth 4) to find an Image Texture node feeding `sock`."""
    if sock is None:
        return None
    visited = set()
    stack = [(sock, 0)]
    while stack:
        s, depth = stack.pop()
        if depth > 4 or not getattr(s, "is_linked", False):
            continue
        for link in s.links:
            node = link.from_node
            if node in visited:
                continue
            visited.add(node)
            if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                return node.image
            for inp in node.inputs:
                if inp.is_linked:
                    stack.append((inp, depth + 1))
    return None


def _export_gbuf_4view(
    out_npz_p: Path,
    init_albedo_p: Path,
    init_normal_p: Path,
    shots_cfg: list[dict],
    work_dir: Path,
    samples: int = 10,
) -> dict:
    """Render exact float32 4-View Cycles G-Buffers (`uv, norm, alpha, rgb`) + initial UV BaseColor/Normal
    for GPU Differentiable Inverse-PBR optimization! Works identically on Tripo GLBs and Pure Blender scenes.
    """
    import time
    import numpy as np

    t0 = time.monotonic()
    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"ok": False, "error": "No scene meshes for G-buffer export"}

    uv_layer_name, created_atlas = _ensure_opt_uv_atlas(meshes)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export initial UV BaseColor & Normal from shader sockets (no image/node name guessing)
    init_alb_saved = None
    init_nrm_saved = None
    if len(meshes) == 1 and not created_atlas:
        mat0 = next((sl.material for sl in meshes[0].material_slots if sl.material and sl.material.use_nodes), None)
        if mat0 and mat0.node_tree:
            nt0 = mat0.node_tree
            has_shader_override = any(nd.name.startswith(("__TVP_", "__AIPBR_")) for nd in nt0.nodes)
            bsdf0 = next((n for n in nt0.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf0 is not None:
                if not has_shader_override:
                    alb_img = _find_upstream_image_for_socket(bsdf0.inputs.get("Base Color"))
                    if alb_img is not None:
                        alb_img.filepath_raw = str(init_albedo_p)
                        alb_img.file_format = "PNG"
                        try:
                            alb_img.save()
                            init_alb_saved = str(init_albedo_p)
                        except Exception:
                            pass
                nrm_img = _find_upstream_image_for_socket(bsdf0.inputs.get("Normal"))
                if nrm_img is not None:
                    nrm_img.filepath_raw = str(init_normal_p)
                    nrm_img.file_format = "PNG"
                    try:
                        nrm_img.save()
                        init_nrm_saved = str(init_normal_p)
                    except Exception:
                        pass
    if init_alb_saved is None:
        # Bake initial Diffuse Color into a clean 1024px atlas so multi-mesh Pure Blender keeps authentic unseen underside!
        bake_im = bpy.data.images.new("__InitAlbBake", width=1024, height=1024, alpha=False)
        bake_im.colorspace_settings.name = "sRGB"
        temp_tex_nodes: list[tuple[Any, Any]] = []
        saved_active_uvs: list[tuple[bpy.types.Object, str]] = []
        try:
            seen_m = set()
            for o in meshes:
                if o.data.uv_layers.active:
                    saved_active_uvs.append((o, o.data.uv_layers.active.name))
                if uv_layer_name in o.data.uv_layers:
                    o.data.uv_layers.active = o.data.uv_layers[uv_layer_name]
                for sl in o.material_slots:
                    mat = sl.material
                    if not mat or not mat.use_nodes or not mat.node_tree or mat.name in seen_m:
                        continue
                    seen_m.add(mat.name)
                    nt = mat.node_tree
                    tn = nt.nodes.new("ShaderNodeTexImage")
                    tn.image = bake_im
                    tn.select = True
                    nt.nodes.active = tn
                    temp_tex_nodes.append((nt, tn))
            scene = bpy.context.scene
            prev_eng = scene.render.engine
            prev_dev = scene.cycles.device
            prev_samp = scene.cycles.samples
            try:
                scene.render.engine = "CYCLES"
                scene.cycles.device = "CPU"
                scene.cycles.samples = 4
                scene.render.bake.use_pass_direct = False
                scene.render.bake.use_pass_indirect = False
                scene.render.bake.use_pass_color = True
                scene.render.bake.margin = 8
                scene.render.bake.use_clear = True
                bpy.ops.object.select_all(action="DESELECT")
                valid_m = [o for o in meshes if len(o.data.polygons) > 0]
                for o in valid_m:
                    o.select_set(True)
                if valid_m:
                    bpy.context.view_layer.objects.active = valid_m[0]
                    bpy.ops.object.bake(type="DIFFUSE")
                    bake_im.filepath_raw = str(init_albedo_p)
                    bake_im.file_format = "PNG"
                    bake_im.save()
                    init_alb_saved = str(init_albedo_p)
            finally:
                scene.render.engine = prev_eng
                scene.cycles.device = prev_dev
                scene.cycles.samples = prev_samp
        except Exception:
            pass
        finally:
            for nt, tn in temp_tex_nodes:
                try:
                    nt.nodes.remove(tn)
                except Exception:
                    pass
            for o, uvn in saved_active_uvs:
                if uvn in o.data.uv_layers:
                    o.data.uv_layers.active = o.data.uv_layers[uvn]
            try:
                bpy.data.images.remove(bake_im, do_unlink=True)
            except Exception:
                pass

    # 2. Render Standard Cycles RGB shots (real lighting/shadows/AgX!) at dense G-buffer resolution (768x576)
    g_shots = []
    for sh in shots_cfg:
        s2 = dict(sh)
        s2["width"] = 768
        s2["height"] = 576
        s2["samples"] = samples
        g_shots.append(s2)
    rgb_caps = _render_shots(g_shots, work_dir / "gbuf_rgb", default_samples=samples)

    # 3. Render exact float32 OpenEXR UV & WorldNormal passes via temporary Emission override material!
    def _make_override_mat(name: str, kind: str) -> bpy.types.Material:
        m = bpy.data.materials.new(name=name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        if kind == "uv":
            uv_n = nt.nodes.new("ShaderNodeUVMap")
            uv_n.uv_map = uv_layer_name
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            cmb = nt.nodes.new("ShaderNodeCombineColor")
            nt.links.new(uv_n.outputs["UV"], sep.inputs["Vector"])
            nt.links.new(sep.outputs["X"], cmb.inputs["Red"])
            nt.links.new(sep.outputs["Y"], cmb.inputs["Green"])
            cmb.inputs["Blue"].default_value = 1.0
            nt.links.new(cmb.outputs["Color"], em.inputs["Color"])
        else:  # world normal packed into [0, 1] -> 0.5 * N + 0.5
            gn = nt.nodes.new("ShaderNodeNewGeometry")
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.operation = "MULTIPLY_ADD"
            nt.links.new(gn.outputs["Normal"], vm.inputs[0])
            vm.inputs[1].default_value = (0.5, 0.5, 0.5)
            vm.inputs[2].default_value = (0.5, 0.5, 0.5)
            nt.links.new(vm.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    uv_mat = _make_override_mat("__GBuf_UV_Mat", "uv")
    nrm_mat = _make_override_mat("__GBuf_Nrm_Mat", "norm")
    scene = bpy.context.scene
    saved_override = scene.view_layers[0].material_override
    saved_vt = scene.view_settings.view_transform
    saved_fmt = scene.render.image_settings.file_format
    saved_cm = scene.render.image_settings.color_mode
    saved_cd = scene.render.image_settings.color_depth
    saved_ft = scene.render.film_transparent
    saved_samples = scene.cycles.samples
    saved_mb = scene.cycles.max_bounces
    saved_den = scene.cycles.use_denoising
    saved_eng = scene.render.engine
    saved_dev = scene.cycles.device

    npz_dict: dict[str, Any] = {}
    all_center, all_span = _resolve_target_bounds("all", meshes)
    cam, cam_data = _setup_studio_lighting_and_cam(scene, all_center, all_span, samples=1)
    tmp_exr = work_dir / "_gbuf_tmp.exr"
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 1
        scene.cycles.max_bounces = 0
        scene.cycles.use_denoising = False
        scene.render.film_transparent = True
        scene.view_settings.view_transform = "Raw"
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "32"

        for sh in g_shots:
            vk = str(sh.get("name") or "").lower()
            if vk not in ("top", "side", "front", "iso") or vk not in rgb_caps:
                continue
            w, h = int(sh["width"]), int(sh["height"])
            scene.render.resolution_x = w
            scene.render.resolution_y = h
            preset = str(sh.get("preset") or vk).lower()
            if preset == "top":
                cam.location = all_center + Vector((0.0, 0.0, all_span * 2.2))
                cam.rotation_euler = Euler((0.0, 0.0, math.pi / 2.0), "XYZ")
                cam_data.type = "ORTHO"
                cam_data.ortho_scale = _ortho_scale_for_view("top", meshes, w, h, 1.32, all_span)
            elif preset == "front":
                el_f = math.radians(float(sh.get("elevation_deg", 0.0)))
                df = all_span * 2.2
                cam.location = all_center + Vector((0.0, -df * math.cos(el_f), df * math.sin(el_f)))
                cam.rotation_euler = _look_at_euler(cam.location, all_center)
                cam_data.type = "ORTHO"
                cam_data.ortho_scale = _ortho_scale_for_view("front", meshes, w, h, 1.30, all_span)
            elif preset == "side":
                cam.location = all_center + Vector((all_span * 2.2, 0.0, 0.0))
                cam.rotation_euler = _look_at_euler(cam.location, all_center)
                cam_data.type = "ORTHO"
                cam_data.ortho_scale = _ortho_scale_for_view("side", meshes, w, h, 1.28, all_span)
            else:
                az_r = math.radians(float(sh.get("azimuth_deg", 42.0)))
                el_r = math.radians(float(sh.get("elevation_deg", 28.0)))
                lens = max(24.0, min(140.0, float(sh.get("lens", 56.0))))
                dm = float(sh.get("distance_mult", round(1.82 * (lens / 45.0), 3)))
                di = all_span * dm
                cam.location = all_center + Vector((di * math.cos(el_r) * math.sin(az_r), -di * math.cos(el_r) * math.cos(az_r), di * math.sin(el_r)))
                cam.rotation_euler = _look_at_euler(cam.location, all_center)
                cam_data.type = "PERSP"
                cam_data.lens = lens

            # UV pass
            scene.view_layers[0].material_override = uv_mat
            scene.render.filepath = str(tmp_exr)
            bpy.ops.render.render(write_still=True)
            im_uv = bpy.data.images.load(str(tmp_exr), check_existing=False)
            try:
                px = np.empty(w * h * 4, dtype=np.float32)
                im_uv.pixels.foreach_get(px)
                px = px.reshape((h, w, 4))[::-1, :, :]
                npz_dict[f"uv_{vk}"] = px[:, :, :2].copy()
                npz_dict[f"alpha_{vk}"] = px[:, :, 3].copy()
            finally:
                bpy.data.images.remove(im_uv, do_unlink=True)

            # WorldNormal pass
            scene.view_layers[0].material_override = nrm_mat
            bpy.ops.render.render(write_still=True)
            im_nm = bpy.data.images.load(str(tmp_exr), check_existing=False)
            try:
                px = np.empty(w * h * 4, dtype=np.float32)
                im_nm.pixels.foreach_get(px)
                px = px.reshape((h, w, 4))[::-1, :, :]
                npz_dict[f"norm_{vk}"] = (px[:, :, :3] * 2.0 - 1.0).copy()
            finally:
                bpy.data.images.remove(im_nm, do_unlink=True)

            # Load corresponding Cycles sRGB render
            im_rgb = bpy.data.images.load(str(rgb_caps[vk]), check_existing=False)
            try:
                rw_i, rh_i = im_rgb.size[0], im_rgb.size[1]
                px = np.empty(rw_i * rh_i * 4, dtype=np.float32)
                im_rgb.pixels.foreach_get(px)
                px = px.reshape((rh_i, rw_i, 4))[::-1, :, :3]
                npz_dict[f"rgb_{vk}"] = np.clip(px, 0.0, 1.0).copy()
            finally:
                bpy.data.images.remove(im_rgb, do_unlink=True)
    finally:
        scene.view_layers[0].material_override = saved_override
        scene.view_settings.view_transform = saved_vt
        scene.render.image_settings.file_format = saved_fmt
        scene.render.image_settings.color_mode = saved_cm
        scene.render.image_settings.color_depth = saved_cd
        scene.render.film_transparent = saved_ft
        scene.cycles.samples = saved_samples
        scene.cycles.max_bounces = saved_mb
        scene.cycles.use_denoising = saved_den
        scene.render.engine = saved_eng
        scene.cycles.device = saved_dev
        _cleanup_studio_rig(scene)
        for m_tmp in (uv_mat, nrm_mat):
            try:
                bpy.data.materials.remove(m_tmp, do_unlink=True)
            except Exception:
                pass
        try:
            if tmp_exr.is_file():
                tmp_exr.unlink()
        except OSError:
            pass

    out_npz_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_p, **npz_dict)
    return {
        "ok": len(npz_dict) > 0,
        "gbufNpz": str(out_npz_p),
        "uvLayer": uv_layer_name,
        "createdAtlas": created_atlas,
        "initAlbedoPath": init_alb_saved,
        "initNormalPath": init_nrm_saved,
        "viewsExported": [k[3:] for k in npz_dict if k.startswith("uv_")],
        "elapsedSec": round(time.monotonic() - t0, 2),
    }


def _apply_opt_pbr(opt_spec: dict | None) -> dict:
    """Apply GPU-optimized standard UV-mapped PBR textures (BaseColor, Normal, Roughness, Metallic)
    cleanly to all opaque non-emissive surfaces in `scene.blend` (keeps emissive lights intact!).
    """
    if not isinstance(opt_spec, dict):
        return {"applied": False}
    maps = opt_spec.get("maps") or {}
    alb_p = maps.get("baseColor")
    if not alb_p or not Path(alb_p).is_file():
        return {"applied": False, "error": "baseColor map missing"}

    _strip_triview_ref_projection()
    _strip_native_pbr_calibration()

    meshes = _scene_mesh_objects(include_guides=False)
    if not meshes:
        return {"applied": False}
    uv_layer_name = str(opt_spec.get("uvLayer") or "")
    if not uv_layer_name:
        uv_layer_name, _ = _ensure_opt_uv_atlas(meshes)

    # Remove stale __OptPBR_* material & images before packing fresh optimized maps
    for old_m in [m for m in bpy.data.materials if m.name == "__OptPBR_Mat"]:
        bpy.data.materials.remove(old_m, do_unlink=True)
    for old_im in [im for im in bpy.data.images if im.name.startswith("__OptPBR_")]:
        bpy.data.images.remove(old_im, do_unlink=True)

    def _load_pack(fp: str | None, name: str, colorspace: str) -> bpy.types.Image | None:
        if not fp or not Path(fp).is_file():
            return None
        im = bpy.data.images.load(str(Path(fp).resolve()), check_existing=False)
        im.name = name
        im.colorspace_settings.name = colorspace
        try:
            im.pack()
        except Exception:
            pass
        return im

    im_alb = _load_pack(alb_p, "__OptPBR_BaseColor", "sRGB")
    im_nrm = _load_pack(maps.get("normal"), "__OptPBR_Normal", "Non-Color")
    im_rgh = _load_pack(maps.get("roughness"), "__OptPBR_Roughness", "Non-Color")
    im_met = _load_pack(maps.get("metallic"), "__OptPBR_Metallic", "Non-Color")

    # Preserve all channels the solver did not measure. Only share a copy
    # across slots that already shared the same source material.
    copies = {}

    def bind(source):
        if source in copies:
            return copies[source]
        if _is_emissive_or_transparent(source):
            return source
        if source is not None and source.use_nodes:
            inputs = [n for n in source.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
            if len(inputs) != 1:
                return source
        mat = source.copy() if source is not None else bpy.data.materials.new(name="__OptPBR_Mat")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_layer_name
        for name, image in (("Base Color", im_alb), ("Normal", im_nrm), ("Roughness", im_rgh), ("Metallic", im_met)):
            if image is None:
                continue
            texture = nt.nodes.new("ShaderNodeTexImage")
            texture.image = image
            nt.links.new(uv.outputs["UV"], texture.inputs["Vector"])
            output = texture.outputs["Color"]
            if name == "Normal":
                normal = nt.nodes.new("ShaderNodeNormalMap")
                normal.uv_map = uv_layer_name
                normal.inputs["Strength"].default_value = float(opt_spec.get("normalStrength", 1.0))
                nt.links.new(output, normal.inputs["Color"])
                output = normal.outputs["Normal"]
            nt.links.new(output, bsdf.inputs[name])
        copies[source] = mat
        return mat

    assigned_slots = 0
    for o in meshes:
        if uv_layer_name in o.data.uv_layers:
            o.data.uv_layers.active = o.data.uv_layers[uv_layer_name]
        if not o.data.materials:
            o.data.materials.append(bind(None))
            assigned_slots += 1
        else:
            for slot in o.material_slots:
                updated = bind(slot.material)
                if updated != slot.material:
                    slot.material = updated
                    assigned_slots += 1

    bpy.context.view_layer.update()
    return {"applied": True, "uvLayer": uv_layer_name, "assignedSlots": assigned_slots, "maps": list(maps.keys())}


# ---------------------------------------------------------------------------
# M2: General Geometry Ops (extrude_outline, revolve_outline, loft_sections,
#     intersect_outlines, hull_section, envelope_check)
# ---------------------------------------------------------------------------

def _clean_2d_ring(raw_pts: list) -> list[tuple[float, float]]:
    """Clean a 2D closed polyline: drop consecutive duplicates and closing repeat."""
    pts: list[tuple[float, float]] = []
    for item in raw_pts or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        x, y = float(item[0]), float(item[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if pts and math.hypot(x - pts[-1][0], y - pts[-1][1]) < 1e-7:
            continue
        pts.append((x, y))
    while len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-7:
        pts.pop()
    return pts


def _signed_area_2d(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _resample_closed_ring(pts: list[tuple[float, float]], n_samples: int) -> list[tuple[float, float]]:
    """Resample a closed 2D polygon uniformly by arc length to exactly n_samples points."""
    m = len(pts)
    if m < 3:
        raise ValueError("Closed outline requires at least 3 distinct points")
    cum = [0.0]
    for i in range(m):
        a = pts[i]
        b = pts[(i + 1) % m]
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = cum[-1]
    if total <= 1e-9:
        raise ValueError("Degenerate zero-perimeter outline")
    out: list[tuple[float, float]] = []
    seg_idx = 0
    for k in range(n_samples):
        target = (total * k) / float(n_samples)
        while seg_idx < m - 1 and cum[seg_idx + 1] < target:
            seg_idx += 1
        seg_len = cum[seg_idx + 1] - cum[seg_idx]
        t = (target - cum[seg_idx]) / seg_len if seg_len > 1e-12 else 0.0
        a = pts[seg_idx]
        b = pts[(seg_idx + 1) % m]
        out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _prepare_part_target(part_id: str, replace: bool = False) -> str:
    pid = str(part_id or "").strip()
    if not pid:
        raise ValueError("part_id is required")
    existing = bpy.data.objects.get(pid)
    if existing is not None:
        if not replace:
            raise ValueError(f"Object '{pid}' already exists; pass replace=true to overwrite")
        bpy.data.objects.remove(existing, do_unlink=True)
    return pid


def _mesh_part_stats(obj: bpy.types.Object) -> dict:
    """Return face/triangle/quad counts, quadRatio, bounds, and closed/manifold checks for one mesh."""
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    me = eval_obj.to_mesh()
    try:
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.transform(obj.matrix_world)
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        n_faces = len(bm.faces)
        n_quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        n_tri_faces = sum(1 for f in bm.faces if len(f.verts) == 3)
        n_ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        n_tris = sum(max(0, len(f.verts) - 2) for f in bm.faces)
        non_manifold = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        if bm.verts:
            xs = [v.co.x for v in bm.verts]
            ys = [v.co.y for v in bm.verts]
            zs = [v.co.z for v in bm.verts]
            mn = [min(xs), min(ys), min(zs)]
            mx = [max(xs), max(ys), max(zs)]
        else:
            mn = [0.0, 0.0, 0.0]
            mx = [0.0, 0.0, 0.0]
        bm.free()
    finally:
        eval_obj.to_mesh_clear()
    is_closed = bool(n_faces > 0 and non_manifold == 0)
    return {
        "partId": obj.name,
        "faces": n_faces,
        "quads": n_quads,
        "triFaces": n_tri_faces,
        "ngonFaces": n_ngons,
        "triangles": n_tris,
        "quadRatio": round(n_quads / max(1, n_faces), 4),
        "nonManifoldEdges": non_manifold,
        "isClosed": is_closed,
        "isWatertight": is_closed,
        "bounds": {
            "x": [round(mn[0], 5), round(mx[0], 5)],
            "y": [round(mn[1], 5), round(mx[1], 5)],
            "z": [round(mn[2], 5), round(mx[2], 5)],
            "min": [round(v, 5) for v in mn],
            "max": [round(v, 5) for v in mx],
            "size": [round(mx[i] - mn[i], 5) for i in range(3)],
        },
    }


def _view_point_to_3d(view: str, a: float, b: float, d: float) -> tuple[float, float, float]:
    if view == "top":
        return (a, b, d)
    if view == "side":
        return (d, a, b)
    if view == "front":
        return (a, d, b)
    raise ValueError(f"Unsupported view: {view!r} (expected top/side/front)")


def _fill_ring_coons_quads(bm: bmesh.types.BMesh, ring_verts: list[bmesh.types.BMVert]) -> list[bmesh.types.BMVert]:
    """Fill a closed even-length ring of BMVerts with a 100%-quad Coons patch grid.

    Returns the list of newly created interior BMVerts (empty for N <= 6).
    """
    n = len(ring_verts)
    if n < 4 or n % 2 != 0:
        raise ValueError(f"Coons quad cap requires an even ring of >= 4 verts, got {n}")
    if n == 4:
        bm.faces.new(tuple(ring_verts))
        return []
    p = max(1, n // 4)
    q = (n // 2) - p
    # Boundary indexing around ring (CCW):
    #   bottom: (i, 0) = ring[i]            for i in 0..p
    #   right:  (p, j) = ring[p + j]        for j in 0..q
    #   top:    (i, q) = ring[2*p + q - i]  for i in 0..p
    #   left:   (0, j) = ring[(n - j) % n]  for j in 0..q
    grid: list[list[bmesh.types.BMVert | None]] = [[None] * (q + 1) for _ in range(p + 1)]
    for i in range(p + 1):
        grid[i][0] = ring_verts[i]
        grid[i][q] = ring_verts[2 * p + q - i]
    for j in range(q + 1):
        grid[p][j] = ring_verts[p + j]
        grid[0][j] = ring_verts[(n - j) % n]

    c00 = grid[0][0].co
    c10 = grid[p][0].co
    c01 = grid[0][q].co
    c11 = grid[p][q].co
    new_verts: list[bmesh.types.BMVert] = []
    for i in range(1, p):
        u = float(i) / float(p)
        for j in range(1, q):
            v = float(j) / float(q)
            co = (
                grid[i][0].co * (1.0 - v)
                + grid[i][q].co * v
                + grid[0][j].co * (1.0 - u)
                + grid[p][j].co * u
                - (
                    c00 * ((1.0 - u) * (1.0 - v))
                    + c10 * (u * (1.0 - v))
                    + c01 * ((1.0 - u) * v)
                    + c11 * (u * v)
                )
            )
            nv = bm.verts.new(co)
            grid[i][j] = nv
            new_verts.append(nv)

    for i in range(p):
        for j in range(q):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    return new_verts


def _build_extruded_bmesh(
    view: str,
    outline: list,
    depth: list,
    *,
    bevel: float = 0.0,
    holes: list | None = None,
) -> bmesh.types.BMesh:
    """Build a closed manifold extruded solid from a 2D outline (plus optional holes) in view world coords."""
    outer = _clean_2d_ring(outline)
    if len(outer) < 3:
        raise ValueError("outline requires at least 3 distinct points")
    if _signed_area_2d(outer) < 0.0:
        outer.reverse()
    hole_rings: list[list[tuple[float, float]]] = []
    for h_raw in holes or []:
        hr = _clean_2d_ring(h_raw)
        if len(hr) >= 3:
            if _signed_area_2d(hr) > 0.0:
                hr.reverse()
            hole_rings.append(hr)
    if not isinstance(depth, (list, tuple)) or len(depth) != 2:
        raise ValueError("depth must be [start, end]")
    d0, d1 = float(depth[0]), float(depth[1])
    if abs(d1 - d0) < 1e-7:
        raise ValueError("depth start and end must be distinct")
    if d0 > d1:
        d0, d1 = d1, d0

    bm = bmesh.new()
    # Fast exact quad-cap path when there are no holes and the outline is a quad (e.g. rectangle/square)
    built_cap = False
    if not hole_rings and len(outer) == 4:
        vs = [bm.verts.new(_view_point_to_3d(view, a, b, d0)) for a, b in outer]
        bm.faces.new(vs)
        built_cap = True
    elif not hole_rings and len(outer) >= 6 and len(outer) % 2 == 0:
        # Try grid_fill for even-vertex simple polygons if polygon is convex
        is_convex = True
        n = len(outer)
        for i in range(n):
            p0 = outer[i]
            p1 = outer[(i + 1) % n]
            p2 = outer[(i + 2) % n]
            cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
            if cross < -1e-9:
                is_convex = False
                break
        if is_convex:
            vs = [bm.verts.new(_view_point_to_3d(view, a, b, d0)) for a, b in outer]
            _fill_ring_coons_quads(bm, vs)
            built_cap = True

    if not built_cap:
        from mathutils import geometry as _mgeo
        poly_loops = [[Vector((a, b, 0.0)) for a, b in outer]]
        flat_2d = list(outer)
        for hr in hole_rings:
            poly_loops.append([Vector((a, b, 0.0)) for a, b in hr])
            flat_2d.extend(hr)
        tris = _mgeo.tessellate_polygon(poly_loops)
        if not tris:
            bm.free()
            raise ValueError("Failed to tessellate outline polygon")
        vs = [bm.verts.new(_view_point_to_3d(view, a, b, d0)) for a, b in flat_2d]
        for i0, i1, i2 in tris:
            if i0 == i1 or i1 == i2 or i2 == i0:
                continue
            try:
                bm.faces.new((vs[i0], vs[i1], vs[i2]))
            except ValueError:
                pass
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
        bmesh.ops.join_triangles(
            bm,
            faces=list(bm.faces),
            angle_face_threshold=0.05,
            angle_shape_threshold=1.57,
            cmp_seam=False,
            cmp_sharp=False,
            cmp_uvs=False,
            cmp_vcols=False,
            cmp_materials=False,
        )

    bm.faces.ensure_lookup_table()
    if not bm.faces:
        bm.free()
        raise ValueError("Extrusion base cap has no valid faces")

    delta = d1 - d0
    delta_vec = Vector((0.0, 0.0, delta)) if view == "top" else (Vector((delta, 0.0, 0.0)) if view == "side" else Vector((0.0, delta, 0.0)))
    ext = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    ext_verts = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_verts, vec=delta_vec)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    bev = float(bevel or 0.0)
    if bev > 1e-6:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bev,
            offset_type="OFFSET",
            segments=2,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    return bm


def _link_bmesh_object(bm: bmesh.types.BMesh, part_id: str) -> bpy.types.Object:
    me = bpy.data.meshes.new(part_id)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(part_id, me)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _op_extrude_outline(spec: dict) -> dict:
    pid = _prepare_part_target(spec.get("part_id"), replace=bool(spec.get("replace", False)))
    view = str(spec.get("view") or "").strip().lower()
    bm = _build_extruded_bmesh(
        view,
        spec.get("outline") or [],
        spec.get("depth"),
        bevel=float(spec.get("bevel", 0.0) or 0.0),
        holes=spec.get("holes"),
    )
    obj = _link_bmesh_object(bm, pid)
    return _mesh_part_stats(obj)


def _op_revolve_outline(spec: dict) -> dict:
    pid = _prepare_part_target(spec.get("part_id"), replace=bool(spec.get("replace", False)))
    axis = str(spec.get("axis") or "z").strip().lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be x, y, or z, got {axis!r}")
    center = spec.get("center") or [0.0, 0.0]
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        raise ValueError("center must be [a, b]")
    c0, c1 = float(center[0]), float(center[1])
    segs = max(8, int(spec.get("segments", 32) or 32))
    if segs % 2 != 0:
        segs += 1  # even count guarantees 100% quad grid_fill end caps

    raw_prof = spec.get("profile") or []
    prof: list[tuple[float, float]] = []
    for item in raw_prof:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        r_v, h_v = max(0.0, float(item[0])), float(item[1])
        if prof and math.hypot(r_v - prof[-1][0], h_v - prof[-1][1]) < 1e-7:
            continue
        prof.append((r_v, h_v))
    if len(prof) < 2:
        raise ValueError("profile requires at least 2 [r, h] points")

    cap_start_h = None
    while len(prof) > 2 and prof[0][0] <= 1e-6:
        cap_start_h = prof.pop(0)[1]
    cap_end_h = None
    while len(prof) > 2 and prof[-1][0] <= 1e-6:
        cap_end_h = prof.pop()[1]
    if len(prof) < 2:
        raise ValueError("profile must contain at least 2 positive-radius [r, h] points")

    def _pt3d(r_val: float, theta: float, h_val: float) -> tuple[float, float, float]:
        u = c0 + r_val * math.cos(theta)
        v = c1 + r_val * math.sin(theta)
        if axis == "z":
            return (u, v, h_val)
        if axis == "y":
            return (u, h_val, v)
        return (h_val, u, v)

    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    for r_v, h_v in prof:
        rr = max(r_v, 1e-4)
        ring = [bm.verts.new(_pt3d(rr, (2.0 * math.pi * i) / segs, h_v)) for i in range(segs)]
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0 = rings[k]
        r1 = rings[k + 1]
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    bm.edges.ensure_lookup_table()

    def _cap_ring_quads(ring_verts: list[bmesh.types.BMVert], r_ring: float, h_ring: float, h_tip: float | None) -> None:
        new_verts = _fill_ring_coons_quads(bm, ring_verts)
        if h_tip is not None and abs(h_tip - h_ring) > 1e-6 and r_ring > 1e-6:
            for nv in new_verts:
                if axis == "z":
                    rad = math.hypot(nv.co.x - c0, nv.co.y - c1)
                    nv.co.z = h_ring + (h_tip - h_ring) * max(0.0, 1.0 - rad / r_ring)
                elif axis == "y":
                    rad = math.hypot(nv.co.x - c0, nv.co.z - c1)
                    nv.co.y = h_ring + (h_tip - h_ring) * max(0.0, 1.0 - rad / r_ring)
                else:
                    rad = math.hypot(nv.co.y - c0, nv.co.z - c1)
                    nv.co.x = h_ring + (h_tip - h_ring) * max(0.0, 1.0 - rad / r_ring)

    _cap_ring_quads(rings[0], prof[0][0], prof[0][1], cap_start_h)
    _cap_ring_quads(rings[-1], prof[-1][0], prof[-1][1], cap_end_h)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    obj = _link_bmesh_object(bm, pid)
    return _mesh_part_stats(obj)


def _op_loft_sections(spec: dict) -> dict:
    pid = _prepare_part_target(spec.get("part_id"), replace=bool(spec.get("replace", False)))
    axis = str(spec.get("axis") or "z").strip().lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be x, y, or z, got {axis!r}")
    raw_secs = spec.get("sections") or []
    if not isinstance(raw_secs, list) or len(raw_secs) < 2:
        raise ValueError("sections must contain at least 2 {t, outline} entries")
    closed_ends = bool(spec.get("closed_ends", True))

    parsed: list[tuple[float, list[tuple[float, float]]]] = []
    for s in raw_secs:
        if not isinstance(s, dict):
            continue
        t_val = float(s["t"])
        ring = _clean_2d_ring(s.get("outline") or [])
        if len(ring) < 3:
            raise ValueError("Each section outline must have at least 3 distinct points")
        if _signed_area_2d(ring) < 0.0:
            ring.reverse()
        parsed.append((t_val, ring))
    if len(parsed) < 2:
        raise ValueError("sections requires at least 2 valid sections")

    # Sort by axis coordinate t ascending
    parsed.sort(key=lambda item: item[0])

    raw_samples = spec.get("samples")
    n_pts = int(raw_samples) if raw_samples is not None else max(16, max(len(r) for _, r in parsed))
    n_pts = max(8, n_pts)
    if n_pts % 2 != 0:
        n_pts += 1

    resampled = [_resample_closed_ring(ring, n_pts) for _, ring in parsed]

    # Phase-align each ring to the previous ring to prevent twist
    for k in range(1, len(resampled)):
        prev_r = resampled[k - 1]
        cur_r = resampled[k]
        best_shift = 0
        best_cost = float("inf")
        for sh in range(n_pts):
            cost = 0.0
            for i in range(n_pts):
                p0 = prev_r[i]
                p1 = cur_r[(i + sh) % n_pts]
                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                cost += dx * dx + dy * dy
            if cost < best_cost:
                best_cost = cost
                best_shift = sh
        if best_shift:
            resampled[k] = cur_r[best_shift:] + cur_r[:best_shift]

    def _sec_pt3d(a: float, b: float, t_val: float) -> tuple[float, float, float]:
        if axis == "z":
            return (a, b, t_val)
        if axis == "y":
            return (a, t_val, b)
        return (t_val, a, b)

    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    for (t_val, _), ring in zip(parsed, resampled):
        rings.append([bm.verts.new(_sec_pt3d(a, b, t_val)) for a, b in ring])

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n_pts):
            ni = (i + 1) % n_pts
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    if closed_ends:
        _fill_ring_coons_quads(bm, list(reversed(rings[0])))
        _fill_ring_coons_quads(bm, rings[-1])

    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    obj = _link_bmesh_object(bm, pid)
    return _mesh_part_stats(obj)


def _op_intersect_outlines(spec: dict) -> dict:
    pid = _prepare_part_target(spec.get("part_id"), replace=bool(spec.get("replace", False)))
    mode = str(spec.get("mode") or "boolean").strip().lower()
    if mode == "voxel":
        npz_path = spec.get("voxel_npz")
        if not npz_path or not Path(str(npz_path)).is_file():
            raise FileNotFoundError(f"voxel mode requires pre-carved voxel_npz: {npz_path}")
        info = _import_voxel_mesh_npz(npz_path, object_name=pid, hide_render=False)
        if not info.get("created"):
            raise RuntimeError(f"Failed to import voxel mesh for '{pid}'")
        obj = bpy.data.objects[pid]
        stats = _mesh_part_stats(obj)
        stats["mode"] = "voxel"
        return stats

    if mode != "boolean":
        raise ValueError(f"intersect_outlines mode must be 'boolean' or 'voxel', got {mode!r}")

    outlines = spec.get("outlines") or {}
    views = [v for v in ("top", "side", "front") if isinstance(outlines.get(v), list) and len(outlines[v]) >= 3]
    if len(views) < 2:
        raise ValueError("intersect_outlines requires at least 2 view outlines among top/side/front")

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    if "top" in views:
        for p in outlines["top"]:
            xs.append(float(p[0]))
            ys.append(float(p[1]))
    if "side" in views:
        for p in outlines["side"]:
            ys.append(float(p[0]))
            zs.append(float(p[1]))
    if "front" in views:
        for p in outlines["front"]:
            xs.append(float(p[0]))
            zs.append(float(p[1]))

    def _padded_span(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return (-2.0, 2.0)
        lo, hi = min(vals), max(vals)
        pad = max(0.25, 0.25 * (hi - lo))
        return (lo - pad, hi + pad)

    x_span = _padded_span(xs)
    y_span = _padded_span(ys)
    z_span = _padded_span(zs)
    depth_by_view = {"top": z_span, "side": x_span, "front": y_span}

    prisms: list[bpy.types.Object] = []
    try:
        for v in views:
            bm = _build_extruded_bmesh(v, outlines[v], list(depth_by_view[v]))
            p_obj = _link_bmesh_object(bm, f"__TmpIntersect_{v}_{pid}")
            prisms.append(p_obj)

        base = prisms[0]
        for other in prisms[1:]:
            bpy.ops.object.select_all(action="DESELECT")
            base.select_set(True)
            bpy.context.view_layer.objects.active = base
            mod = base.modifiers.new("ExactIntersect", "BOOLEAN")
            mod.operation = "INTERSECT"
            mod.solver = "EXACT"
            if hasattr(mod, "use_self"):
                mod.use_self = True
            if hasattr(mod, "use_hole_tolerant"):
                mod.use_hole_tolerant = True
            mod.object = other
            bpy.ops.object.modifier_apply(modifier=mod.name)
            bpy.data.objects.remove(other, do_unlink=True)
        prisms = [base]

        # Clean up residual degenerate faces & verify outward normals
        bm_clean = bmesh.new()
        bm_clean.from_mesh(base.data)
        bmesh.ops.remove_doubles(bm_clean, verts=list(bm_clean.verts), dist=1e-5)
        bmesh.ops.dissolve_degenerate(bm_clean, dist=1e-5, edges=list(bm_clean.edges))
        bmesh.ops.recalc_face_normals(bm_clean, faces=list(bm_clean.faces))
        bm_clean.to_mesh(base.data)
        bm_clean.free()
        base.data.update()
        base.name = pid
        if base.data:
            base.data.name = pid
        stats = _mesh_part_stats(base)
        stats["mode"] = "boolean"
        return stats
    except Exception:
        for o in prisms:
            if o and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        raise


def _resolve_hull_object(explicit_name: str | None) -> bpy.types.Object:
    if not explicit_name or not str(explicit_name).strip():
        raise ValueError("Explicit mesh object name is required (specify 'object' / 'hull_object')")
    name = str(explicit_name).strip()
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "MESH":
        avail = sorted(o.name for o in _scene_mesh_objects())
        raise ValueError(f"Mesh object not found: {name!r} (available: {avail})")
    return obj


def _op_hull_section(spec: dict) -> dict:
    axis = str(spec.get("axis") or "z").strip().lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be x, y, or z, got {axis!r}")
    at = float(spec["at"])
    obj = _resolve_hull_object(spec.get("object"))

    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    me = eval_obj.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.transform(obj.matrix_world)
    finally:
        eval_obj.to_mesh_clear()

    plane_co = Vector((at, 0.0, 0.0)) if axis == "x" else (Vector((0.0, at, 0.0)) if axis == "y" else Vector((0.0, 0.0, at)))
    plane_no = Vector((1.0, 0.0, 0.0)) if axis == "x" else (Vector((0.0, 1.0, 0.0)) if axis == "y" else Vector((0.0, 0.0, 1.0)))

    res = bmesh.ops.bisect_plane(
        bm,
        geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
        plane_co=plane_co,
        plane_no=plane_no,
        dist=1e-5,
        clear_inner=False,
        clear_outer=False,
    )
    cut_edges = [g for g in res.get("geom_cut", []) if isinstance(g, bmesh.types.BMEdge)]

    # Chain cut edges into 2D polygon loops
    adj: dict[int, list[int]] = {}
    vert_pos: dict[int, tuple[float, float]] = {}

    def _proj_2d(co: Vector) -> tuple[float, float]:
        if axis == "z":
            return (round(float(co.x), 5), round(float(co.y), 5))
        if axis == "y":
            return (round(float(co.x), 5), round(float(co.z), 5))
        return (round(float(co.y), 5), round(float(co.z), 5))

    for e in cut_edges:
        v0, v1 = e.verts[0], e.verts[1]
        if (v0.co - v1.co).length < 1e-7:
            continue
        i0, i1 = v0.index if v0.index >= 0 else id(v0), v1.index if v1.index >= 0 else id(v1)
        vert_pos[i0] = _proj_2d(v0.co)
        vert_pos[i1] = _proj_2d(v1.co)
        adj.setdefault(i0, []).append(i1)
        adj.setdefault(i1, []).append(i0)

    bm.free()

    visited_edges: set[tuple[int, int]] = set()
    loops: list[list[list[float]]] = []
    for start in list(adj.keys()):
        for nxt in adj[start]:
            ek = (min(start, nxt), max(start, nxt))
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start, nxt]
            prev, curr = start, nxt
            while True:
                moved = False
                for cand in adj.get(curr, ()):
                    ck = (min(curr, cand), max(curr, cand))
                    if ck in visited_edges:
                        continue
                    visited_edges.add(ck)
                    if cand == start:
                        moved = False
                        break
                    chain.append(cand)
                    prev, curr = curr, cand
                    moved = True
                    break
                if not moved:
                    break
            if len(chain) >= 3:
                loops.append([[vert_pos[vid][0], vert_pos[vid][1]] for vid in chain])

    coords = ["x", "y"] if axis == "z" else (["x", "z"] if axis == "y" else ["y", "z"])
    return {
        "axis": axis,
        "at": round(at, 5),
        "object": obj.name,
        "coords": coords,
        "loopCount": len(loops),
        "loops": loops,
    }


def _voxelize_mesh_z_rays(
    obj: bpy.types.Object,
    xs: list[float],
    ys: list[float],
    zs: list[float],
    dx: float,
    dy: float,
) -> "np.ndarray":
    """Exact inside/outside 3D voxel occupancy via Z-column BVHTree raycasting."""
    import numpy as np
    from mathutils.bvhtree import BVHTree

    nx, ny, nz = len(xs), len(ys), len(zs)
    occ = np.zeros((nx, ny, nz), dtype=bool)
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    me = eval_obj.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()
        eval_obj.to_mesh_clear()

    z_arr = np.asarray(zs, dtype=np.float64)
    z_start = float(zs[0]) - 0.5
    z_limit = float(zs[-1]) + 0.5
    ray_dir = Vector((0.0, 0.0, 1.0))
    eps_z = max(1e-5, (zs[-1] - zs[0]) * 1e-5)
    jx = 1.37e-4 * dx
    jy = 2.71e-4 * dy

    for ix, xv in enumerate(xs):
        rx = xv + jx
        for iy, yv in enumerate(ys):
            ry = yv + jy
            hits: list[float] = []
            cur_z = z_start
            for _ in range(64):
                loc, _no, _idx, _dist = bvh.ray_cast(Vector((rx, ry, cur_z)), ray_dir)
                if loc is None or loc.z > z_limit:
                    break
                hits.append(float(loc.z))
                cur_z = float(loc.z) + eps_z
            if len(hits) >= 2:
                # Odd-even parity fill along Z column
                for k in range(0, len(hits) - 1, 2):
                    z_a, z_b = hits[k], hits[k + 1]
                    occ[ix, iy, (z_arr >= z_a) & (z_arr <= z_b)] = True
    return occ


def _mask_bbox_world(mask: "np.ndarray", xs: list[float], ys: list[float], zs: list[float], dx: float, dy: float, dz: float) -> dict | None:
    import numpy as np
    if not mask.any():
        return None
    ix, iy, iz = np.nonzero(mask)
    return {
        "x": [round(xs[int(ix.min())] - 0.5 * dx, 4), round(xs[int(ix.max())] + 0.5 * dx, 4)],
        "y": [round(ys[int(iy.min())] - 0.5 * dy, 4), round(ys[int(iy.max())] + 0.5 * dy, 4)],
        "z": [round(zs[int(iz.min())] - 0.5 * dz, 4), round(zs[int(iz.max())] + 0.5 * dz, 4)],
    }


def _largest_region_bbox(mask: "np.ndarray", xs: list[float], ys: list[float], zs: list[float], dx: float, dy: float, dz: float) -> dict | None:
    """Return the world bbox of the largest 6-connected component in a 3D boolean grid."""
    import numpy as np
    if not mask.any():
        return None
    try:
        from scipy import ndimage as _ndi
        lab, n = _ndi.label(mask)
        if n > 0:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            best_id = int(np.argmax(sizes))
            return _mask_bbox_world(lab == best_id, xs, ys, zs, dx, dy, dz)
    except Exception:
        pass
    return _mask_bbox_world(mask, xs, ys, zs, dx, dy, dz)


def _op_envelope_check(spec: dict) -> dict:
    import numpy as np

    hull_obj = _resolve_hull_object(spec.get("hull_object"))
    raw_parts = spec.get("parts")
    if isinstance(raw_parts, list) and raw_parts:
        part_objs = []
        for pname in raw_parts:
            o = bpy.data.objects.get(str(pname))
            if o is None or o.type != "MESH":
                raise ValueError(f"Part object not found: {pname!r}")
            part_objs.append(o)
    else:
        part_objs = [o for o in _scene_mesh_objects() if o is not hull_obj]

    all_objs = [hull_obj, *part_objs]
    mn, mx = _world_bounds(all_objs)
    span = [max(1e-4, mx[i] - mn[i]) for i in range(3)]
    pad = [0.02 * s for s in span]
    lo = [mn[i] - pad[i] for i in range(3)]
    hi = [mx[i] + pad[i] for i in range(3)]
    full_span = [hi[i] - lo[i] for i in range(3)]
    longest = max(full_span)

    res = max(16, min(96, int(spec.get("resolution", 48) or 48)))
    vox = longest / float(res)
    nx = max(6, int(math.ceil(full_span[0] / vox)))
    ny = max(6, int(math.ceil(full_span[1] / vox)))
    nz = max(6, int(math.ceil(full_span[2] / vox)))
    dx, dy, dz = full_span[0] / nx, full_span[1] / ny, full_span[2] / nz
    xs = [lo[0] + (i + 0.5) * dx for i in range(nx)]
    ys = [lo[1] + (j + 0.5) * dy for j in range(ny)]
    zs = [lo[2] + (k + 0.5) * dz for k in range(nz)]
    vox_vol = dx * dy * dz

    hull_occ = _voxelize_mesh_z_rays(hull_obj, xs, ys, zs, dx, dy)
    hull_cnt = int(hull_occ.sum())

    union_parts = np.zeros_like(hull_occ)
    parts_report = []
    for p_obj in part_objs:
        p_occ = _voxelize_mesh_z_rays(p_obj, xs, ys, zs, dx, dy)
        union_parts |= p_occ
        p_cnt = int(p_occ.sum())
        ex_mask = p_occ & (~hull_occ)
        ex_cnt = int(ex_mask.sum())
        ex_ratio = float(ex_cnt) / float(max(1, p_cnt))
        parts_report.append({
            "partId": p_obj.name,
            "volume": round(p_cnt * vox_vol, 6),
            "excessVolume": round(ex_cnt * vox_vol, 6),
            "excessRatio": round(ex_ratio, 4),
            "excessBbox": _largest_region_bbox(ex_mask, xs, ys, zs, dx, dy, dz),
        })

    all_excess = union_parts & (~hull_occ)
    uncovered = hull_occ & (~union_parts)
    uncovered_cnt = int(uncovered.sum())
    uncovered_ratio = float(uncovered_cnt) / float(max(1, hull_cnt))
    total_excess_cnt = int(all_excess.sum())

    return {
        "hullObject": hull_obj.name,
        "gridShape": [nx, ny, nz],
        "hullVolume": round(hull_cnt * vox_vol, 6),
        "partsVolume": round(int(union_parts.sum()) * vox_vol, 6),
        "uncoveredRatio": round(uncovered_ratio, 4),
        "uncoveredVolume": round(uncovered_cnt * vox_vol, 6),
        "totalExcessVolume": round(total_excess_cnt * vox_vol, 6),
        "maxExcessBbox": _largest_region_bbox(all_excess, xs, ys, zs, dx, dy, dz),
        "maxUncoveredBbox": _largest_region_bbox(uncovered, xs, ys, zs, dx, dy, dz),
        "parts": parts_report,
    }


# ---------------------------------------------------------------------------
# Main Dispatch
# ---------------------------------------------------------------------------
result: dict = {"ok": True, "op": OP, "blendPath": str(BLEND_PATH)}

if OP == "init":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if REQ.get("base_glb_spec"):
        result["baseGlbImport"] = _import_and_align_base_glb(REQ.get("base_glb_spec"), _shots_dir_path())
    _run_user_script(REQ.get("script_path"))
    if REQ.get("silhouette_snap_spec"):
        result["silhouetteSnap"] = _apply_silhouette_ffd_snap(REQ.get("silhouette_snap_spec"))
    if REQ.get("iso_camera_spec"):
        result["isoCameraFit"] = _optimize_iso_camera(REQ.get("iso_camera_spec"), _shots_dir_path())
    if REQ.get("native_pbr_spec"):
        result["nativePbrCalibration"] = _apply_native_pbr_calibration(REQ.get("native_pbr_spec"))
    if REQ.get("triview_proj_spec"):
        result["triviewProjection"] = _apply_triview_ref_projection(_apply_iso_fit_to_triview(REQ.get("triview_proj_spec"), result.get("isoCameraFit")))
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("shots"):
        result["captures"] = _render_shots(_apply_iso_fit_to_shots(REQ["shots"], result.get("isoCameraFit")), _shots_dir_path(), int(REQ.get("samples", 14)))
    if REQ.get("preview_glb_path"):
        _export_fast_preview_glb(Path(REQ["preview_glb_path"]))
        result["previewGlbPath"] = REQ["preview_glb_path"]
    result["scene"] = _summarize_scene()

elif OP == "exec":
    if BLEND_PATH.is_file() and not bool(REQ.get("clear_scene", False)):
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    if bool(REQ.get("strip_triview_projection", False)):
        _strip_triview_ref_projection()
    if REQ.get("base_glb_spec"):
        result["baseGlbImport"] = _import_and_align_base_glb(REQ.get("base_glb_spec"), _shots_dir_path())
    _run_user_script(REQ.get("script_path"))
    if REQ.get("silhouette_snap_spec"):
        result["silhouetteSnap"] = _apply_silhouette_ffd_snap(REQ.get("silhouette_snap_spec"))
    if REQ.get("iso_camera_spec"):
        result["isoCameraFit"] = _optimize_iso_camera(REQ.get("iso_camera_spec"), _shots_dir_path())
    if REQ.get("native_pbr_spec"):
        result["nativePbrCalibration"] = _apply_native_pbr_calibration(REQ.get("native_pbr_spec"))
    if REQ.get("triview_proj_spec"):
        result["triviewProjection"] = _apply_triview_ref_projection(_apply_iso_fit_to_triview(REQ.get("triview_proj_spec"), result.get("isoCameraFit")))
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("shots"):
        fitted_shots = _apply_iso_fit_to_shots(REQ["shots"], result.get("isoCameraFit"))
        result["captures"] = _render_shots(fitted_shots, _shots_dir_path(), int(REQ.get("samples", 14)))
        pid_views, pid_legend = _render_part_id_views(fitted_shots, _shots_dir_path())
        if pid_views:
            result["partIdViews"] = pid_views
            result["partIdLegend"] = pid_legend
    result["interfaceAudit"] = _audit_3d_interfaces()
    if REQ.get("preview_glb_path"):
        _export_fast_preview_glb(Path(REQ["preview_glb_path"]))
        result["previewGlbPath"] = REQ["preview_glb_path"]
    result["scene"] = _summarize_scene()

elif OP == "capture":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    if bool(REQ.get("strip_triview_projection", False)):
        _strip_triview_ref_projection()
    shots = REQ.get("shots") or [
        {"name": "iso", "target": "all", "azimuth_deg": 42, "elevation_deg": 28, "distance_mult": 1.75},
        {"name": "top", "target": "all", "preset": "top"},
        {"name": "front", "target": "all", "preset": "front"},
        {"name": "side", "target": "all", "preset": "side"},
    ]
    result["captures"] = _render_shots(shots, _shots_dir_path(), int(REQ.get("samples", 14)))
    pid_views, pid_legend = _render_part_id_views(shots, _shots_dir_path())
    if pid_views:
        result["partIdViews"] = pid_views
        result["partIdLegend"] = pid_legend
    result["interfaceAudit"] = _audit_3d_interfaces()
    result["scene"] = _summarize_scene()

elif OP == "inspect":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    result["interfaceAudit"] = _audit_3d_interfaces()
    result["scene"] = _summarize_scene()

elif OP == "audit_interfaces":
    if REQ.get("glb_path") and Path(str(REQ["glb_path"])).is_file():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(REQ["glb_path"]))
    elif BLEND_PATH.is_file():
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        raise FileNotFoundError(f"Session blend or glb_path not found: {BLEND_PATH}")
    if REQ.get("script_path"):
        _run_user_script(REQ.get("script_path"))
    result["interfaceAudit"] = _audit_3d_interfaces()
    result["scene"] = _summarize_scene()

elif OP == "visual_hull_guide":
    if BLEND_PATH.is_file() and not bool(REQ.get("clear_scene", False)):
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    if "ship_len" in REQ or "shipLen" in REQ:
        raise ValueError("visual_hull_guide does not accept 'ship_len'/'shipLen'; pass explicit 'targetLength'")
    raw_vh_len = REQ.get("targetLength", REQ.get("target_length"))
    vh_info = _build_visual_hull_guide(
        REQ.get("visual_hull_spec") or {},
        target_length=(float(raw_vh_len) if raw_vh_len is not None else None),
        z_origin=float(REQ.get("z_origin", 0.0)),
    )
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    result["visualHull"] = vh_info
    result["scene"] = _summarize_scene()

elif OP == "voxel_carve":
    if BLEND_PATH.is_file() and not bool(REQ.get("clear_scene", True)):
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    vc_spec = dict(REQ.get("voxel_carve_spec") or REQ.get("visual_hull_spec") or {})
    vc_spec.setdefault("asBaseMesh", True)
    vc_spec.setdefault("objectName", str(REQ.get("object_name") or "Carved_BaseMesh"))
    raw_vc_len = REQ.get("targetLength", REQ.get("target_length"))
    vc_info = _build_visual_hull_guide(
        vc_spec,
        target_length=(float(raw_vc_len) if raw_vc_len is not None else None),
        z_origin=float(REQ.get("z_origin", 0.0)),
    )
    if vc_info.get("created") and bool(REQ.get("optimize_topology", False)):
        kit_dir = str(Path(__file__).resolve().parent)
        if kit_dir not in sys.path:
            sys.path.insert(0, kit_dir)
        from assetstudio_topo_optimizer import optimize_quad_topology
        carved_obj = bpy.data.objects.get(vc_info["objectName"])
        if carved_obj is not None:
            result["topoOptimize"] = optimize_quad_topology(
                carved_obj,
                fair_iters=int(REQ.get("fair_iters", 6)),
                equalize_iters=int(REQ.get("equalize_iters", 4)),
            )
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("preview_glb_path"):
        _export_fast_preview_glb(Path(REQ["preview_glb_path"]))
    if REQ.get("shots"):
        result["captures"] = _render_shots(REQ["shots"], _shots_dir_path(), int(REQ.get("samples", 14)))
    if bool(REQ.get("run_topo_audit", False)):
        kit_dir = str(Path(__file__).resolve().parent)
        if kit_dir not in sys.path:
            sys.path.insert(0, kit_dir)
        from assetstudio_topo_audit import render_topo_6view_audit
        result["topoAudit"] = render_topo_6view_audit(
            _scene_mesh_objects(),
            _shots_dir_path() / "topo_audit",
            samples=int(REQ.get("topo_samples", 8)),
        )
    result["voxelCarve"] = vc_info
    result["scene"] = _summarize_scene()

elif OP == "topo_optimize":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    kit_dir = str(Path(__file__).resolve().parent)
    if kit_dir not in sys.path:
        sys.path.insert(0, kit_dir)
    from assetstudio_topo_optimizer import optimize_quad_topology

    opt_spec = dict(REQ.get("topo_optimize_spec") or {})
    target_names = set(opt_spec.get("object_names") or [])
    ref_obj_name = opt_spec.get("target_surface_object")
    ref_obj = bpy.data.objects.get(ref_obj_name) if ref_obj_name else None
    targets = [o for o in _scene_mesh_objects() if (not target_names or o.name in target_names) and o is not ref_obj]
    opt_reports = []
    for o in targets:
        opt_reports.append(
            optimize_quad_topology(
                o,
                target_surface_obj=ref_obj,
                fair_iters=int(opt_spec.get("fair_iters", 8)),
                equalize_iters=int(opt_spec.get("equalize_iters", 6)),
                fair_strength=float(opt_spec.get("fair_strength", 0.45)),
                equalize_strength=float(opt_spec.get("equalize_strength", 0.32)),
                preserve_sharp_deg=float(opt_spec.get("preserve_sharp_deg", 42.0)),
                pin_boundaries=bool(opt_spec.get("pin_boundaries", True)),
                pin_vgroups=opt_spec.get("pin_vgroups"),
                guide_curves=opt_spec.get("guide_curves"),
                guide_radius=float(opt_spec.get("guide_radius", 0.08)),
                max_drift_ratio=opt_spec.get("max_drift_ratio"),
            )
        )
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("preview_glb_path"):
        _export_fast_preview_glb(Path(REQ["preview_glb_path"]))
    if bool(opt_spec.get("render_audit", True)):
        from assetstudio_topo_audit import render_topo_6view_audit
        result["topoAudit"] = render_topo_6view_audit(
            targets,
            _shots_dir_path() / "topo_audit",
            joint_zones=opt_spec.get("joint_zones"),
            samples=int(opt_spec.get("samples", 8)),
        )
    result["topoOptimize"] = {"ok": True, "objects": opt_reports}
    result["scene"] = _summarize_scene()

elif OP == "topo_audit":
    if REQ.get("glb_path") and Path(str(REQ["glb_path"])).is_file():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(REQ["glb_path"]))
    elif BLEND_PATH.is_file():
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        raise FileNotFoundError(f"Session blend or glb_path not found: {BLEND_PATH}")
    if REQ.get("script_path"):
        _run_user_script(REQ.get("script_path"))
    kit_dir = str(Path(__file__).resolve().parent)
    if kit_dir not in sys.path:
        sys.path.insert(0, kit_dir)
    from assetstudio_topo_audit import diagnose_mesh_topology, render_topo_6view_audit

    audit_spec = dict(REQ.get("topo_audit_spec") or {})
    target_names = set(audit_spec.get("object_names") or [])
    targets = [o for o in _scene_mesh_objects() if (not target_names or o.name in target_names)]
    if bool(audit_spec.get("render_views", True)):
        result["topoAudit"] = render_topo_6view_audit(
            targets,
            _shots_dir_path() / "topo_audit",
            joint_zones=audit_spec.get("joint_zones"),
            width=int(audit_spec.get("width", 640)),
            height=int(audit_spec.get("height", 640)),
            samples=int(audit_spec.get("samples", 8)),
            wire_width=float(audit_spec.get("wire_width", 0.042)),
            mark_bad_poles=bool(audit_spec.get("mark_bad_poles", True)),
        )
    else:
        objs_diag = []
        for o in targets:
            d = diagnose_mesh_topology(o, joint_zones=audit_spec.get("joint_zones"))
            d.pop("_faceGroupMap", None)
            d.pop("_highStressPoles", None)
            objs_diag.append(d)
        result["topoAudit"] = {
            "ok": True,
            "objects": objs_diag,
            "overallTopologyScore": round(sum(d.get("topologyScore", 0.0) for d in objs_diag) / max(1, len(objs_diag)), 2),
        }
    result["scene"] = _summarize_scene()

elif OP == "silhouette_snap":
    if BLEND_PATH.is_file() and not bool(REQ.get("clear_scene", False)):
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    if REQ.get("script_path"):
        _run_user_script(REQ.get("script_path"))
    if bool(REQ.get("strip_triview_projection", False)):
        _strip_triview_ref_projection()
    result["silhouetteSnap"] = _apply_silhouette_ffd_snap(REQ.get("silhouette_snap_spec"))
    if REQ.get("iso_camera_spec"):
        result["isoCameraFit"] = _optimize_iso_camera(REQ.get("iso_camera_spec"), _shots_dir_path())
    if REQ.get("native_pbr_spec"):
        result["nativePbrCalibration"] = _apply_native_pbr_calibration(REQ.get("native_pbr_spec"))
    if REQ.get("triview_proj_spec"):
        result["triviewProjection"] = _apply_triview_ref_projection(_apply_iso_fit_to_triview(REQ.get("triview_proj_spec"), result.get("isoCameraFit")))
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("shots"):
        fitted_shots = _apply_iso_fit_to_shots(REQ["shots"], result.get("isoCameraFit"))
        result["captures"] = _render_shots(fitted_shots, _shots_dir_path(), int(REQ.get("samples", 14)))
        pid_views, pid_legend = _render_part_id_views(fitted_shots, _shots_dir_path())
        if pid_views:
            result["partIdViews"] = pid_views
            result["partIdLegend"] = pid_legend
    result["interfaceAudit"] = _audit_3d_interfaces()
    result["scene"] = _summarize_scene()

elif OP == "fit_iso_camera":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    result["isoCameraFit"] = _optimize_iso_camera(REQ.get("iso_camera_spec") or {}, _shots_dir_path())
    if REQ.get("shots"):
        fitted_shots = _apply_iso_fit_to_shots(REQ["shots"], result.get("isoCameraFit"))
        result["captures"] = _render_shots(fitted_shots, _shots_dir_path(), int(REQ.get("samples", 14)))
        pid_views, pid_legend = _render_part_id_views(fitted_shots, _shots_dir_path())
        if pid_views:
            result["partIdViews"] = pid_views
            result["partIdLegend"] = pid_legend
    result["interfaceAudit"] = _audit_3d_interfaces()
    result["scene"] = _summarize_scene()

elif OP == "auto_fit":
    af_spec = dict(REQ.get("autofit_spec") or {})
    if BLEND_PATH.is_file() and not bool(REQ.get("clear_scene", False)):
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
        if REQ.get("base_glb_spec") and not af_spec.get("paramSpace"):
            result["baseGlbImport"] = _import_and_align_base_glb(REQ.get("base_glb_spec"), _shots_dir_path())
        if REQ.get("script_path") and not af_spec.get("paramSpace"):
            _run_user_script(REQ.get("script_path"))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if REQ.get("base_glb_spec") and not af_spec.get("paramSpace"):
            result["baseGlbImport"] = _import_and_align_base_glb(REQ.get("base_glb_spec"), _shots_dir_path())
        if REQ.get("script_path") and not af_spec.get("paramSpace"):
            _run_user_script(REQ.get("script_path"))
    if bool(REQ.get("strip_triview_projection", True)):
        _strip_triview_ref_projection()
    if REQ.get("silhouette_snap_spec") and not af_spec.get("paramSpace"):
        result["silhouetteSnap"] = _apply_silhouette_ffd_snap(REQ.get("silhouette_snap_spec"))
    # Pre-solve exact ISO & Front camera angles BEFORE 4-view auto_fit so auto_fit uses exact cameras!
    if REQ.get("iso_camera_spec") and not af_spec.get("paramSpace"):
        pre_iso = _optimize_iso_camera(REQ.get("iso_camera_spec"), _shots_dir_path())
        result["isoCameraFit"] = pre_iso
        if isinstance(pre_iso, dict) and pre_iso.get("ok"):
            ca_m = dict(af_spec.get("cameraAngles") or {})
            ca_m["isoAzimuthDeg"] = pre_iso["isoAzimuthDeg"]
            ca_m["isoElevationDeg"] = pre_iso["isoElevationDeg"]
            ca_m["isoLens"] = pre_iso["isoLens"]
            ca_m["distanceMult"] = pre_iso.get("distanceMult", 1.82)
            if pre_iso.get("frontElevationDeg") is not None:
                ca_m["frontElevationDeg"] = pre_iso["frontElevationDeg"]
            af_spec["cameraAngles"] = ca_m
    if REQ.get("script_path") and af_spec.get("paramSpace"):
        af_spec["scriptPath"] = REQ.get("script_path")
    af_res = _run_autofit_optimizer(af_spec, _shots_dir_path())
    result["autoFit"] = af_res
    if not af_res.get("ok", False):
        result["ok"] = False
    else:
        if REQ.get("silhouette_snap_spec") and af_spec.get("paramSpace"):
            result["silhouetteSnap"] = _apply_silhouette_ffd_snap(REQ.get("silhouette_snap_spec"))
        if REQ.get("iso_camera_spec") and (af_spec.get("paramSpace") or float(af_res.get("improvement", 0.0)) > 0.3):
            result["isoCameraFit"] = _optimize_iso_camera(REQ.get("iso_camera_spec"), _shots_dir_path())
        if REQ.get("native_pbr_spec"):
            result["nativePbrCalibration"] = _apply_native_pbr_calibration(REQ.get("native_pbr_spec"))
        if REQ.get("triview_proj_spec"):
            result["triviewProjection"] = _apply_triview_ref_projection(_apply_iso_fit_to_triview(REQ.get("triview_proj_spec"), result.get("isoCameraFit")))
        _cleanup_studio_rig(bpy.context.scene)
        if bool(REQ.get("save_blend", True)):
            bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
        if REQ.get("shots"):
            result["captures"] = _render_shots(_apply_iso_fit_to_shots(REQ["shots"], result.get("isoCameraFit")), _shots_dir_path(), int(REQ.get("samples", 14)))
    result["scene"] = _summarize_scene()

elif OP == "bake_export":
    if bool(REQ.get("clear_scene", False)) or not BLEND_PATH.is_file():
        bpy.ops.wm.read_factory_settings(use_empty=True)
    else:
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    if bool(REQ.get("strip_triview_projection", False)):
        _strip_triview_ref_projection()
    if REQ.get("script_path"):
        _run_user_script(REQ.get("script_path"))
    if REQ.get("native_pbr_spec"):
        result["nativePbrCalibration"] = _apply_native_pbr_calibration(REQ.get("native_pbr_spec"))
    if REQ.get("triview_proj_spec"):
        result["triviewProjection"] = _apply_triview_ref_projection(REQ.get("triview_proj_spec"))
    if REQ.get("script_path") or REQ.get("native_pbr_spec") or REQ.get("triview_proj_spec") or bool(REQ.get("strip_triview_projection", False)):
        _cleanup_studio_rig(bpy.context.scene)
        if bool(REQ.get("save_blend", True)):
            bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    export_meta = _do_bake_export(Path(REQ["out_glb"]), Path(REQ["tiles_dir"]))
    result.update(export_meta)
    result["scene"] = _summarize_scene()

elif OP == "export_diff_geo":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    result["diffGeoExport"] = _export_diff_geo(
        Path(REQ["out_mesh_npz"]),
        protect_rigid=bool(REQ.get("protect_rigid", False)),
    )
    result["scene"] = _summarize_scene()

elif OP == "apply_diff_geo":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    result["diffGeoApply"] = _apply_diff_geo(Path(REQ["verts_npz"]), list(REQ.get("slices") or []))
    if REQ.get("iso_camera_spec"):
        result["isoCameraFit"] = _optimize_iso_camera(REQ.get("iso_camera_spec"), _shots_dir_path())
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("shots"):
        fitted_shots = _apply_iso_fit_to_shots(REQ["shots"], result.get("isoCameraFit"))
        result["captures"] = _render_shots(fitted_shots, _shots_dir_path(), int(REQ.get("samples", 14)))
        pid_views, pid_legend = _render_part_id_views(fitted_shots, _shots_dir_path())
        if pid_views:
            result["partIdViews"] = pid_views
            result["partIdLegend"] = pid_legend
    result["interfaceAudit"] = _audit_3d_interfaces()
    result["scene"] = _summarize_scene()

elif OP == "export_gbuf_4view":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    g_res = _export_gbuf_4view(
        Path(REQ["out_gbuf_npz"]),
        Path(REQ["init_albedo_path"]),
        Path(REQ["init_normal_path"]),
        list(REQ.get("shots") or []),
        _shots_dir_path(),
        samples=int(REQ.get("samples", 10)),
    )
    result["gbufExport"] = g_res
    if g_res.get("createdAtlas") and bool(REQ.get("save_blend", True)):
        _cleanup_studio_rig(bpy.context.scene)
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    result["scene"] = _summarize_scene()

elif OP == "apply_opt_pbr":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    result["optPbrApply"] = _apply_opt_pbr(REQ.get("opt_pbr_spec"))
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("shots"):
        result["captures"] = _render_shots(REQ["shots"], _shots_dir_path(), int(REQ.get("samples", 14)))
    result["scene"] = _summarize_scene()

elif OP in ("extrude_outline", "revolve_outline", "loft_sections", "intersect_outlines"):
    if BLEND_PATH.is_file() and not bool(REQ.get("clear_scene", False)):
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    geo_spec = dict(REQ.get("geo_spec") or {})
    if OP == "extrude_outline":
        part_res = _op_extrude_outline(geo_spec)
    elif OP == "revolve_outline":
        part_res = _op_revolve_outline(geo_spec)
    elif OP == "loft_sections":
        part_res = _op_loft_sections(geo_spec)
    else:
        part_res = _op_intersect_outlines(geo_spec)
    _cleanup_studio_rig(bpy.context.scene)
    if bool(REQ.get("save_blend", True)):
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    if REQ.get("preview_glb_path"):
        _export_fast_preview_glb(Path(REQ["preview_glb_path"]))
    if REQ.get("shots"):
        result["captures"] = _render_shots(REQ["shots"], _shots_dir_path(), int(REQ.get("samples", 14)))
    result["part"] = part_res
    result["scene"] = _summarize_scene()

elif OP == "hull_section":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    result["hullSection"] = _op_hull_section(dict(REQ.get("geo_spec") or {}))
    result["scene"] = _summarize_scene()

elif OP == "envelope_check":
    if not BLEND_PATH.is_file():
        raise FileNotFoundError(f"Session blend not found: {BLEND_PATH}")
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    result["envelopeCheck"] = _op_envelope_check(dict(REQ.get("geo_spec") or {}))
    result["scene"] = _summarize_scene()

else:
    raise ValueError(f"Unsupported blender_session op: {OP}")

META_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print("BLENDER_SESSION_OK:", json.dumps({"op": OP, "meshCount": result.get("scene", {}).get("meshCount")}, ensure_ascii=False))
