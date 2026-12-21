"""Headless Blender delivery bridge (M5): normalize, extract textures, build LODs + colliders,
export multi-format engine presets (GLB, FBX, OBJ, USD, .blend), and round-trip verify every file.

Invoked as:
  blender --background --factory-startup --python bridges/blender_deliver.py -- <source_path> <spec_json> <out_meta_json>
"""
from __future__ import annotations

import json
import shutil
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

EXPORT_SCALE_KEY = "assetstudio_export_scale"


def export_portable_fbx(**options):
    """Write embedded images with portable names, without leaking build paths.

    The Blender add-on normally emits two references per image, including
    the absolute destination on the workstation. Edit only typed string
    properties before Blender computes offsets, never the embedded bytes.
    This runs in an isolated, single-export Blender process.
    """
    from io_scene_fbx import encode_bin
    from pathlib import PureWindowsPath
    import struct

    write = encode_bin.write
    visited = False

    def portable(path, root, version):
        nonlocal visited
        stack = [root]
        while stack:
            element = stack.pop()
            stack.extend(element.elems)
            for i, kind in enumerate(element.props_type):
                if kind != encode_bin.data_types.STRING:
                    continue
                value = element.props[i][4:]
                if b"\0" in value:
                    continue
                path_value = PureWindowsPath(value.decode("utf-8",errors="replace"))
                if path_value.anchor or ".." in path_value.parts:
                    clean = path_value.name.encode("utf-8")
                    element.props[i] = struct.pack("<I",len(clean)) + clean
        visited = True
        return write(path, root, version)

    encode_bin.write = portable
    try:
        result = bpy.ops.export_scene.fbx(**options, path_mode="COPY", embed_textures=True)
        if not visited or "FINISHED" not in result:
            raise RuntimeError("Portable FBX serialization was not available")
    finally:
        encode_bin.write = write


def _scene_mesh_objects() -> list[bpy.types.Object]:
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]


def _world_bounds(objs: list[bpy.types.Object]) -> tuple[list[float], list[float]]:
    pts: list[Vector] = []
    deps = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        eo = o.evaluated_get(deps)
        for c in eo.bound_box:
            pts.append(eo.matrix_world @ Vector(c))
    if not pts:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    mn = [min(p[i] for p in pts) for i in range(3)]
    mx = [max(p[i] for p in pts) for i in range(3)]
    return mn, mx


def _mesh_stats(objs: list[bpy.types.Object]) -> dict:
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    n_faces = 0
    n_quads = 0
    n_ngons = 0
    n_tris = 0
    non_manifold = 0
    zero_area = 0
    for o in objs:
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        try:
            bm = bmesh.new()
            bm.from_mesh(me)
            n_faces += len(bm.faces)
            n_quads += sum(1 for f in bm.faces if len(f.verts) == 4)
            n_ngons += sum(1 for f in bm.faces if len(f.verts) > 4)
            n_tris += sum(max(0, len(f.verts) - 2) for f in bm.faces)
            non_manifold += sum(1 for e in bm.edges if len(e.link_faces) > 2)
            zero_area += sum(1 for f in bm.faces if f.calc_area() < 1e-10)
            bm.free()
        finally:
            eo.to_mesh_clear()
    mn, mx = _world_bounds(objs)
    size = [mx[i] - mn[i] for i in range(3)]
    longest = max(size) if size else 0.0
    return {
        "partCount": len(objs),
        "faces": n_faces,
        "quads": n_quads,
        "ngons": n_ngons,
        "triangles": n_tris,
        "quadRatio": round(n_quads / max(1, n_faces), 4),
        "nonManifoldEdges": non_manifold,
        "zeroAreaFaces": zero_area,
        "longest": round(longest, 5),
        "bounds": {
            "min": [round(v, 5) for v in mn],
            "max": [round(v, 5) for v in mx],
            "size": [round(v, 5) for v in size],
        },
    }


def _load_source(src_path: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = src_path.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(src_path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(src_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src_path))
    else:
        raise ValueError(f"Unsupported source asset extension: {ext}")
    bpy.context.view_layer.update()


def _bake_world_transforms_and_normalize(objs: list[bpy.types.Object], target_length: float | None) -> float:
    """Apply all modifiers & parent transforms, scale to target_length (or EXPORT_SCALE_KEY),
    and ground origin at bottom center (X/Y centered at 0, min Z = 0). Returns final longest side.
    """
    bpy.context.view_layer.update()
    # Apply modifiers and detach parents keeping world transform
    for o in objs:
        mw = o.matrix_world.copy()
        if o.parent is not None:
            o.parent = None
            o.matrix_world = mw
        deps = bpy.context.evaluated_depsgraph_get()
        eo = o.evaluated_get(deps)
        new_me = bpy.data.meshes.new_from_object(eo)
        o.modifiers.clear()
        old_me = o.data
        o.data = new_me
        if old_me and old_me.users == 0:
            bpy.data.meshes.remove(old_me)
        # Bake matrix_world into vertex coordinates so object transform is identity
        o.data.transform(o.matrix_world)
        o.matrix_world = Matrix.Identity(4)

    # Remove non-mesh helper objects (cameras/lights/empties from imported GLBs)
    for o in list(bpy.context.scene.objects):
        if o not in objs:
            bpy.data.objects.remove(o, do_unlink=True)

    bpy.context.view_layer.update()
    mn, mx = _world_bounds(objs)
    size = [mx[i] - mn[i] for i in range(3)]
    cur_longest = max(size) if size else 0.0
    if cur_longest <= 1e-6:
        raise ValueError("Scene meshes have zero bounding extent")

    if target_length is not None and float(target_length) > 0.0:
        scale_f = float(target_length) / cur_longest
    else:
        exp_sc = float(bpy.context.scene.get(EXPORT_SCALE_KEY, 1.0) or 1.0)
        scale_f = exp_sc if abs(exp_sc - 1.0) > 1e-6 else 1.0

    cx = 0.5 * (mn[0] + mx[0])
    cy = 0.5 * (mn[1] + mx[1])
    z0 = mn[2]
    mat = Matrix.Diagonal((scale_f, scale_f, scale_f, 1.0)) @ Matrix.Translation((-cx, -cy, -z0))
    for o in objs:
        o.data.transform(mat)
        o.data.update()

    bpy.context.scene[EXPORT_SCALE_KEY] = 1.0
    bpy.context.view_layer.update()
    mn2, mx2 = _world_bounds(objs)
    return max(mx2[i] - mn2[i] for i in range(3))


def _save_image_raw_png(img: bpy.types.Image, dst: Path) -> bool:
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not img.packed_file and img.filepath:
            src_fp = Path(bpy.path.abspath(img.filepath))
            if src_fp.is_file() and src_fp.suffix.lower() == ".png":
                if src_fp.resolve() != dst.resolve():
                    shutil.copyfile(src_fp, dst)
                return dst.is_file() and dst.stat().st_size > 0
        # Write via temp copy so we never mutate the scene's original image settings
        _ = len(img.pixels)
        dup = img.copy()
        try:
            dup.filepath_raw = str(dst)
            dup.file_format = "PNG"
            dup.save()
            return dst.is_file() and dst.stat().st_size > 0
        finally:
            bpy.data.images.remove(dup)
    except Exception:
        return False


def _find_upstream_image_and_channel(sock) -> tuple[bpy.types.Image | None, int | None]:
    """Walk upstream shader links (up to depth 4) to find an Image Texture node and optional RGB channel index."""
    visited = set()
    stack = [(sock, 0, None)]
    ch_names = {"Red": 0, "R": 0, "Green": 1, "G": 1, "Blue": 2, "B": 2}
    while stack:
        s, depth, ch = stack.pop()
        if depth > 4 or not getattr(s, "is_linked", False):
            continue
        for link in s.links:
            node = link.from_node
            out_sock = link.from_socket
            next_ch = ch
            if node.type in ("SEPARATE_COLOR", "SEPRGB") and next_ch is None:
                next_ch = ch_names.get(getattr(out_sock, "name", ""), None)
            if node in visited:
                continue
            visited.add(node)
            if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                return node.image, next_ch
            for inp in node.inputs:
                if inp.is_linked:
                    stack.append((inp, depth + 1, next_ch))
    return None, None


def _find_upstream_image(sock) -> bpy.types.Image | None:
    img, _ = _find_upstream_image_and_channel(sock)
    return img


def _extract_raw_textures(objs: list[bpy.types.Object], raw_dir: Path) -> dict:
    """Extract PBR texture maps (including emission, transmission, thickness) for every distinct texture set."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[str, dict] = {}
    default_scalars = {
        "albedo": [1.0, 1.0, 1.0],
        "roughness": 0.5,
        "metallic": 0.0,
        "emission_strength": 0.0,
        "transmission": 0.0,
        "ior": 1.5,
        "attenuation_color": [1.0, 1.0, 1.0],
        "attenuation_distance": 0.5,
    }

    for o in objs:
        for slot in o.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            bc_img = _find_upstream_image(bsdf.inputs.get("Base Color")) if bsdf.inputs.get("Base Color") else None
            gkey = bc_img.name if bc_img is not None else "__default__"
            grp = groups.get(gkey)
            if grp is None:
                grp = {
                    "key": gkey,
                    "materials": [],
                    "files": {},
                    "channels": {},
                    "scalars": dict(default_scalars),
                    "got_scalar": False,
                }
                groups[gkey] = grp
            if mat.name not in grp["materials"]:
                grp["materials"].append(mat.name)

            if not grp["got_scalar"]:
                bc = bsdf.inputs.get("Base Color")
                if bc is not None and hasattr(bc, "default_value"):
                    dv = bc.default_value
                    grp["scalars"]["albedo"] = [float(dv[0]), float(dv[1]), float(dv[2])]
                rg = bsdf.inputs.get("Roughness")
                if rg is not None:
                    grp["scalars"]["roughness"] = float(rg.default_value)
                mt = bsdf.inputs.get("Metallic")
                if mt is not None:
                    grp["scalars"]["metallic"] = float(mt.default_value)
                grp["got_scalar"] = True

            # Extended scalar properties (keep max/active values across materials in this texture set)
            em_s = bsdf.inputs.get("Emission Strength")
            if em_s is not None and float(em_s.default_value) > grp["scalars"]["emission_strength"]:
                grp["scalars"]["emission_strength"] = float(em_s.default_value)
            tr_w = bsdf.inputs.get("Transmission Weight")
            if tr_w is not None and float(tr_w.default_value) > grp["scalars"]["transmission"]:
                grp["scalars"]["transmission"] = float(tr_w.default_value)
            ior_in = bsdf.inputs.get("IOR")
            if ior_in is not None and (grp["scalars"]["transmission"] > 0.01 or (tr_w is not None and tr_w.is_linked)):
                grp["scalars"]["ior"] = float(ior_in.default_value)
            for node in mat.node_tree.nodes:
                if node.type == "VOLUME_ABSORPTION":
                    vc = node.inputs.get("Color")
                    if vc is not None:
                        dv = vc.default_value
                        grp["scalars"]["attenuation_color"] = [float(dv[0]), float(dv[1]), float(dv[2])]
                    vd = node.inputs.get("Density")
                    if vd is not None and float(vd.default_value) > 1e-4:
                        grp["scalars"]["attenuation_distance"] = round(1.0 / float(vd.default_value), 4)

            set_idx = list(groups.keys()).index(gkey)
            sdir = raw_dir if (len(groups) == 1 and set_idx == 0) else (raw_dir / f"set{set_idx}")
            sdir.mkdir(parents=True, exist_ok=True)

            for ch_name, sock_name in (
                ("albedo", "Base Color"),
                ("normal", "Normal"),
                ("roughness", "Roughness"),
                ("metallic", "Metallic"),
                ("emission", "Emission Color"),
                ("transmission", "Transmission Weight"),
            ):
                if ch_name in grp["files"]:
                    continue
                sock = bsdf.inputs.get(sock_name)
                if sock is None:
                    continue
                img, ch_idx = _find_upstream_image_and_channel(sock)
                if img is not None:
                    dst = sdir / f"{ch_name}.png"
                    if _save_image_raw_png(img, dst):
                        grp["files"][ch_name] = str(dst)
                        if ch_idx is not None:
                            grp["channels"][ch_name] = int(ch_idx)

            # glTF Material Output sockets: Occlusion (AO) and Thickness (Volume)
            for node in mat.node_tree.nodes:
                if node.type == "GROUP" and node.node_tree and "gltf" in node.node_tree.name.lower():
                    if "ao" not in grp["files"] and "Occlusion" in node.inputs:
                        img, ch_idx = _find_upstream_image_and_channel(node.inputs["Occlusion"])
                        if img is not None:
                            dst = sdir / "ao.png"
                            if _save_image_raw_png(img, dst):
                                grp["files"]["ao"] = str(dst)
                                grp["channels"]["ao"] = 0 if ch_idx is None else int(ch_idx)
                    if "thickness" not in grp["files"] and "Thickness" in node.inputs:
                        img, ch_idx = _find_upstream_image_and_channel(node.inputs["Thickness"])
                        if img is not None:
                            dst = sdir / "thickness.png"
                            if _save_image_raw_png(img, dst):
                                grp["files"]["thickness"] = str(dst)
                                grp["channels"]["thickness"] = 1 if ch_idx is None else int(ch_idx)

            if "ao" not in grp["files"]:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        nm = (node.name + " " + node.image.name).lower()
                        if "ao" in nm or "occlusion" in nm or "orm" in nm:
                            dst = sdir / "ao.png"
                            if _save_image_raw_png(node.image, dst):
                                grp["files"]["ao"] = str(dst)
                                if "orm" in nm:
                                    grp["channels"]["ao"] = 0
                                break

    sets_out = [
        {
            "index": idx,
            "name": g["key"],
            "materials": g["materials"],
            "files": g["files"],
            "channels": g["channels"],
            "scalars": g["scalars"],
        }
        for idx, g in enumerate(groups.values())
    ]
    if not sets_out:
        return {"files": {}, "channels": {}, "scalars": dict(default_scalars), "sets": [], "textureSets": 1}
    return {
        "files": sets_out[0]["files"],
        "channels": sets_out[0]["channels"],
        "scalars": sets_out[0]["scalars"],
        "sets": sets_out,
        "textureSets": len(sets_out),
    }


def _build_convex_collider(src_obj: bpy.types.Object, name: str, max_faces: int) -> bpy.types.Object:
    """Create a simplified convex hull collider (<= max_faces) from one mesh object."""
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    bm.transform(src_obj.matrix_world)
    res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    hull_geom = set(res.get("geom", []))
    # Delete interior/unused geometry not on the convex hull boundary
    del_faces = [f for f in bm.faces if f not in hull_geom]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    del_verts = [v for v in bm.verts if not v.link_faces]
    if del_verts:
        bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    col_obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(col_obj)

    if len(col_obj.data.polygons) > max_faces:
        ratio = max(0.05, min(0.95, float(max_faces) / float(len(col_obj.data.polygons))))
        mod = col_obj.modifiers.new("HullDecimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        bpy.ops.object.select_all(action="DESELECT")
        col_obj.select_set(True)
        bpy.context.view_layer.objects.active = col_obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        # Re-convexify after COLLAPSE decimation so the collider stays strictly convex.
        bm_post = bmesh.new()
        bm_post.from_mesh(col_obj.data)
        res_post = bmesh.ops.convex_hull(bm_post, input=list(bm_post.verts))
        hull_post = set(res_post.get("geom", []))
        del_f2 = [f for f in bm_post.faces if f not in hull_post]
        if del_f2:
            bmesh.ops.delete(bm_post, geom=del_f2, context="FACES")
        del_v2 = [v for v in bm_post.verts if not v.link_faces]
        if del_v2:
            bmesh.ops.delete(bm_post, geom=del_v2, context="VERTS")
        bmesh.ops.recalc_face_normals(bm_post, faces=list(bm_post.faces))
        bm_post.to_mesh(col_obj.data)
        bm_post.free()
        col_obj.data.update()
    return col_obj


def _make_joined_lod(src_objs: list[bpy.types.Object], name: str, ratio: float) -> bpy.types.Object:
    """Duplicate LOD0 meshes, join into one clean LOD mesh, and apply Decimate when ratio < 1.0."""
    dups: list[bpy.types.Object] = []
    for o in src_objs:
        me_copy = o.data.copy()
        dup = bpy.data.objects.new(f"__tmp_{name}_{o.name}", me_copy)
        dup.matrix_world = o.matrix_world.copy()
        bpy.context.collection.objects.link(dup)
        dups.append(dup)

    bpy.ops.object.select_all(action="DESELECT")
    for d in dups:
        d.select_set(True)
    bpy.context.view_layer.objects.active = dups[0]
    if len(dups) > 1:
        bpy.ops.object.join()
    lod_obj = bpy.context.active_object
    lod_obj.name = name
    lod_obj.data.name = name

    if ratio < 0.999:
        mod = lod_obj.modifiers.new("LodDecimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.02, min(0.99, float(ratio)))
        bpy.ops.object.modifier_apply(modifier=mod.name)

    return lod_obj


def _trace_socket_image(sock, *, max_depth: int = 4) -> dict | None:
    """Trace upstream from a shader input socket to find its `TEX_IMAGE`, channel ('rgb'|'r'|'g'|'b'|'a'), and invert flag."""
    if sock is None or not getattr(sock, "is_linked", False):
        return None
    visited = set()
    # State: (socket, channel, invert, depth)
    stack = [(sock, "rgb", False, 0)]
    while stack:
        cur_sock, chan, inv, depth = stack.pop()
        if depth > max_depth or not getattr(cur_sock, "is_linked", False):
            continue
        for link in cur_sock.links:
            node = link.from_node
            out_sock = link.from_socket
            key = (node.as_pointer(), out_sock.name)
            if key in visited:
                continue
            visited.add(key)
            if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                eff_chan = "a" if out_sock.name == "Alpha" else chan
                return {
                    "node": node,
                    "image": node.image,
                    "channel": eff_chan,
                    "invert": inv,
                    "direct": (depth == 0 and eff_chan == "rgb" and not inv),
                }
            if node.type in ("SEPARATE_COLOR", "SEPRGB"):
                ch_map = {"Red": "r", "Green": "g", "Blue": "b", "R": "r", "G": "g", "B": "b"}
                next_chan = ch_map.get(out_sock.name, chan)
                inp = node.inputs.get("Color") or (node.inputs[0] if node.inputs else None)
                if inp is not None:
                    stack.append((inp, next_chan, inv, depth + 1))
            elif node.type == "MATH" and getattr(node, "operation", "") == "SUBTRACT":
                # Detect `1.0 - smoothness` inversion pattern used by Unity MetallicSmoothness
                if len(node.inputs) >= 2 and not node.inputs[0].is_linked and abs(float(node.inputs[0].default_value) - 1.0) < 1e-3 and node.inputs[1].is_linked:
                    stack.append((node.inputs[1], chan, not inv, depth + 1))
            elif node.type == "INVERT":
                inp = node.inputs.get("Color") or (node.inputs[1] if len(node.inputs) > 1 else None)
                if inp is not None:
                    stack.append((inp, chan, not inv, depth + 1))
            elif node.type in ("NORMAL_MAP", "BUMP"):
                inp = node.inputs.get("Color") or node.inputs.get("Height")
                if inp is not None:
                    stack.append((inp, chan, inv, depth + 1))
            else:
                for inp in node.inputs:
                    if inp.is_linked:
                        stack.append((inp, chan, inv, depth + 1))
    return None


def _inspect_material_texture_channels(mat) -> dict[str, dict]:
    """Return active semantic PBR texture channels (`base_color`, `normal`, `roughness`, `metallic`, `occlusion`, `emission`, `alpha`, `specular`) for a Blender material."""
    if not mat or not getattr(mat, "node_tree", None):
        return {}
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    channels: dict[str, dict] = {}
    if bsdf is not None:
        role_sockets = (
            ("base_color", ("Base Color",)),
            ("normal", ("Normal",)),
            ("roughness", ("Roughness",)),
            ("metallic", ("Metallic",)),
            ("emission", ("Emission Color", "Emission")),
            ("alpha", ("Alpha",)),
            ("specular", ("Specular IOR Level", "Specular", "Specular Tint")),
        )
        for role, sock_names in role_sockets:
            for sname in sock_names:
                sock = bsdf.inputs.get(sname)
                if sock is not None and sock.is_linked:
                    info = _trace_socket_image(sock)
                    if info is not None:
                        channels[role] = info
                        break
    # Check glTF Material Output (or any Group node with an Occlusion input)
    for node in nt.nodes:
        if node.type == "GROUP":
            occ = node.inputs.get("Occlusion")
            if occ is not None and occ.is_linked:
                info = _trace_socket_image(occ)
                if info is not None:
                    channels["occlusion"] = info
                    break
    return channels


def _count_object_texture_channels(objs: list[bpy.types.Object]) -> tuple[int, dict[str, int]]:
    """Count total semantic PBR texture bindings across all material slots on `objs`."""
    total = 0
    by_role: dict[str, int] = {}
    for o in objs:
        for s in o.material_slots:
            m = s.material
            if not m:
                continue
            chans = _inspect_material_texture_channels(m)
            for role in chans:
                total += 1
                by_role[role] = by_role.get(role, 0) + 1
    return total, by_role


def _extract_image_channel_png(
    img: bpy.types.Image,
    channel: str,
    invert: bool,
    cache_dir: Path,
    cache: dict[tuple[str, str, bool], bpy.types.Image],
) -> bpy.types.Image | None:
    """Extract a single channel (optionally inverted) from a Blender Image into a cached Non-Color grayscale PNG."""
    import re as _re
    import numpy as _np

    key = (img.name, channel, bool(invert))
    if key in cache:
        return cache[key]

    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return None
    buf = _np.empty(w * h * 4, dtype=_np.float32)
    img.pixels.foreach_get(buf)
    out_rgba = buf.reshape(h, w, 4)
    ch_idx = {"r": 0, "g": 1, "b": 2, "a": 3}.get(channel, 0)
    # This is a private snapshot. A second full float RGBA array would
    # allocate another 256 MiB for every 4K scalar channel we unpack.
    gray = out_rgba[:, :, ch_idx].copy()
    if invert:
        _np.subtract(1.0, gray, out=gray)
    out_rgba[:, :, 0] = gray
    out_rgba[:, :, 1] = gray
    out_rgba[:, :, 2] = gray
    out_rgba[:, :, 3] = 1.0
    del gray

    safe_stem = _re.sub(r"[^A-Za-z0-9_-]", "_", Path(img.name).stem).strip("_")[:40] or "tex"
    suffix = f"{channel}{'_inv' if invert else ''}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{safe_stem}_{suffix}.png"

    tmp_im = bpy.data.images.new(f"__tmp_{safe_stem}_{suffix}", width=w, height=h, alpha=False)
    try:
        tmp_im.pixels.foreach_set(out_rgba.ravel())
        del out_rgba, buf
        tmp_im.filepath_raw = str(dst)
        tmp_im.file_format = "PNG"
        tmp_im.save()
    finally:
        bpy.data.images.remove(tmp_im)

    loaded = bpy.data.images.load(str(dst.resolve()), check_existing=True)
    try:
        loaded.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    cache[key] = loaded
    return loaded


def _prepare_materials_for_export(
    objs: list[bpy.types.Object],
    fmt: str,
    tmp_tex_dir: Path,
) -> dict:
    """Adapt Blender material node graphs before export so every format-supported map survives round-trip.

    - FBX: Unpack packed ORM / MetallicSmoothness channels (`Separate Color` / `1-Alpha`) into direct
      grayscale `TEX_IMAGE -> Principled BSDF.Roughness` & `.Metallic` links (which `PrincipledBSDFWrapper`
      supports). Record any `occlusion` (AO) maps as format-unsupported with explicit delivery notices.
    - USD: Unpack `1-Alpha` smoothness inversion into a direct grayscale Roughness map, and record
      `occlusion` bindings so `_patch_usd_occlusion_maps` wires `UsdPreviewSurface.inputs:occlusion`.
    - GLB: Unpack `1-Alpha` smoothness inversion into a direct grayscale Roughness map.
    """
    explained_unsupported_count = 0
    explained_maps: list[dict] = []
    notices: list[str] = []
    usd_occ_bindings: dict[str, dict] = {}
    channel_cache: dict[tuple[str, str, bool], bpy.types.Image] = {}

    # Count slot usage per material so explained unsupported ref count matches per-slot accounting
    mat_slot_counts: dict[str, int] = {}
    unique_mats: list[bpy.types.Material] = []
    seen_m: set[str] = set()
    for o in objs:
        for s in o.material_slots:
            m = s.material
            if not m:
                continue
            mat_slot_counts[m.name] = mat_slot_counts.get(m.name, 0) + 1
            if m.name not in seen_m:
                seen_m.add(m.name)
                unique_mats.append(m)

    fbx_ao_mats: list[str] = []

    for mat in unique_mats:
        if not getattr(mat, "node_tree", None):
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        chans = _inspect_material_texture_channels(mat)

        if fmt == "fbx":
            # Blender's FBX writer expects a direct diffuse image connection.
            # A glTF importer inserts a multiply node for COLOR_0. Export that
            # colour as a vertex layer alongside the actual base image.
            base = chans.get("base_color")
            if base and not base["direct"]:
                sock=bsdf.inputs["Base Color"]
                top=sock.links[0].from_node
                nodes=[i.links[0].from_node for i in top.inputs if i.enabled and i.is_linked]
                if (top.type in {"MIX","MIX_RGB"} and getattr(top,"blend_type",None)=="MULTIPLY"
                        and any(n.type in {"VERTEX_COLOR","ATTRIBUTE"} for n in nodes)):
                    tex=next((n for n in nodes if n.type=="TEX_IMAGE" and n.image==base["image"]),None)
                    if tex:
                        nt.links.new(tex.outputs["Color"],sock)
            # Unpack Roughness & Metallic whenever they pass through Separate Color / Math nodes
            for role, sock_name in (("roughness", "Roughness"), ("metallic", "Metallic")):
                info = chans.get(role)
                if not info or info["direct"]:
                    continue
                unpacked = _extract_image_channel_png(
                    info["image"],
                    info["channel"] if info["channel"] in ("r", "g", "b", "a") else "r",
                    info["invert"],
                    tmp_tex_dir,
                    channel_cache,
                )
                if unpacked is None:
                    continue
                sock = bsdf.inputs.get(sock_name)
                if sock is None:
                    continue
                for lnk in list(sock.links):
                    nt.links.remove(lnk)
                tn = nt.nodes.new("ShaderNodeTexImage")
                tn.image = unpacked
                source = next((n for n in nt.nodes if n.type=="TEX_IMAGE" and n.image==info["image"]),None)
                if source and source.inputs["Vector"].is_linked:
                    nt.links.new(source.inputs["Vector"].links[0].from_socket,tn.inputs["Vector"])
                nt.links.new(tn.outputs["Color"], sock)

            # FBX 7.4 material schema truly cannot carry standalone Ambient Occlusion maps
            if "occlusion" in chans:
                cnt = mat_slot_counts.get(mat.name, 1)
                explained_unsupported_count += cnt
                fbx_ao_mats.append(mat.name)
                explained_maps.append({
                    "format": "fbx",
                    "material": mat.name,
                    "channel": "occlusion",
                    "slotCount": cnt,
                    "reason": "FBX 7.4 material schema has no standalone Ambient Occlusion texture slot",
                })

        elif fmt == "usd":
            # Unpack inverted smoothness (`1 - Alpha`) so UsdPreviewSurface gets a direct roughness map
            r_info = chans.get("roughness")
            if r_info and r_info["invert"]:
                unpacked = _extract_image_channel_png(
                    r_info["image"],
                    r_info["channel"] if r_info["channel"] in ("r", "g", "b", "a") else "a",
                    True,
                    tmp_tex_dir,
                    channel_cache,
                )
                if unpacked is not None:
                    sock = bsdf.inputs.get("Roughness")
                    if sock is not None:
                        for lnk in list(sock.links):
                            nt.links.remove(lnk)
                        tn = nt.nodes.new("ShaderNodeTexImage")
                        tn.image = unpacked
                        nt.links.new(tn.outputs["Color"], sock)

            # Record AO binding to wire UsdPreviewSurface.inputs:occlusion right after wm.usd_export
            occ_info = chans.get("occlusion")
            if occ_info is not None:
                usd_occ_bindings[mat.name] = {
                    "image": occ_info["image"],
                    "channel": occ_info["channel"] if occ_info["channel"] in ("r", "g", "b", "a") else "r",
                }

        elif fmt == "glb":
            r_info = chans.get("roughness")
            if r_info and r_info["invert"]:
                unpacked = _extract_image_channel_png(
                    r_info["image"],
                    r_info["channel"] if r_info["channel"] in ("r", "g", "b", "a") else "a",
                    True,
                    tmp_tex_dir,
                    channel_cache,
                )
                if unpacked is not None:
                    sock = bsdf.inputs.get("Roughness")
                    if sock is not None:
                        for lnk in list(sock.links):
                            nt.links.remove(lnk)
                        tn = nt.nodes.new("ShaderNodeTexImage")
                        tn.image = unpacked
                        nt.links.new(tn.outputs["Color"], sock)

    if fbx_ao_mats:
        sample_names = ", ".join(fbx_ao_mats[:4]) + (f" 等 {len(fbx_ao_mats)} 个材质" if len(fbx_ao_mats) > 4 else "")
        notices.append(
            f"FBX 材质格式不支持独立环境光遮蔽（AO/Occlusion）贴图通道，已跳过 {explained_unsupported_count} 处 AO 节点绑定（{sample_names}）；原始 AO/ORM 贴图文件仍随交付包保留。"
        )

    return {
        "explainedUnsupportedCount": explained_unsupported_count,
        "explainedUnsupportedMaps": explained_maps,
        "notices": notices,
        "usdOcclusionBindings": usd_occ_bindings,
    }


def _patch_usd_occlusion_maps(usd_path: Path, usd_occ_bindings: dict[str, dict]) -> int:
    """Wire `UsdPreviewSurface.inputs:occlusion` on exported USD materials using OpenUSD (`pxr`).

    Reuses an existing ORM `UsdUVTexture` shader when present, or writes a standalone AO texture under
    `<usd_dir>/textures/` and creates a `UsdUVTexture` shader connected to the material's UV reader.
    Returns the number of USD materials patched.
    """
    if not usd_occ_bindings or not usd_path.is_file():
        return 0
    try:
        from pxr import Sdf, Usd, UsdShade
    except Exception:
        return 0

    import re as _re

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return 0

    patched = 0
    saved_ao_files: dict[str, str] = {}
    tex_dir = usd_path.parent / "textures"

    def _norm_m(s: str) -> str:
        return _re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_").lower()

    norm_bindings = {_norm_m(k): (k, v) for k, v in usd_occ_bindings.items()}

    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        bname_attr = prim.GetAttribute("userProperties:blender:data_name")
        bname = str(bname_attr.Get()) if (bname_attr and bname_attr.HasValue()) else prim.GetName()
        match = usd_occ_bindings.get(bname)
        if match is None:
            nb = norm_bindings.get(_norm_m(bname)) or norm_bindings.get(_norm_m(prim.GetName()))
            match = nb[1] if nb else None
        if match is None:
            continue

        # Locate UsdPreviewSurface, existing UsdUVTexture shaders, and UV PrimvarReader
        preview_shader = None
        uv_reader = None
        tex_shaders: list[tuple[UsdShade.Shader, str]] = []
        for child in prim.GetChildren():
            sh = UsdShade.Shader(child)
            if not sh:
                continue
            sid = sh.GetIdAttr().Get()
            if sid == "UsdPreviewSurface":
                preview_shader = sh
            elif sid == "UsdPrimvarReader_float2":
                uv_reader = sh
            elif sid == "UsdUVTexture":
                f_in = sh.GetInput("file")
                fpath = str(f_in.Get().path) if (f_in and f_in.Get()) else ""
                tex_shaders.append((sh, fpath))

        if preview_shader is None:
            continue
        occ_in = preview_shader.GetInput("occlusion")
        if occ_in and occ_in.HasConnectedSource():
            continue

        img = match["image"]
        chan = match.get("channel", "r")
        img_stem = _norm_m(Path(img.name).stem)

        # Reuse existing ORM UsdUVTexture if its filename matches this image
        target_shader = None
        for sh, fpath in tex_shaders:
            if _norm_m(Path(fpath).stem) == img_stem:
                target_shader = sh
                break

        if target_shader is None:
            # Save standalone AO PNG beside USD textures and create a UsdUVTexture shader
            rel_path = saved_ao_files.get(img.name)
            if rel_path is None:
                safe_name = _re.sub(r"[^A-Za-z0-9_-]", "_", Path(img.name).stem).strip("_")[:48] or "ao"
                dst_png = tex_dir / f"{safe_name}.png"
                if _save_image_raw_png(img, dst_png):
                    rel_path = f"./textures/{dst_png.name}"
                    saved_ao_files[img.name] = rel_path
            if rel_path is None:
                continue
            ao_prim_path = prim.GetPath().AppendChild("AO_Texture")
            ao_sh = UsdShade.Shader.Define(stage, ao_prim_path)
            ao_sh.CreateIdAttr("UsdUVTexture")
            ao_sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(rel_path))
            ao_sh.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            ao_sh.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            ao_sh.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            if uv_reader is not None:
                ao_sh.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_reader.ConnectableAPI(), "result")
            ao_sh.CreateOutput(chan, Sdf.ValueTypeNames.Float)
            target_shader = ao_sh
        else:
            if not target_shader.GetOutput(chan):
                target_shader.CreateOutput(chan, Sdf.ValueTypeNames.Float)

        preview_shader.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(
            target_shader.ConnectableAPI(), chan
        )
        patched += 1

    if patched > 0:
        stage.GetRootLayer().Save()
    return patched


def _inspect_usd_file_occlusion_materials(usd_path: Path) -> set[str]:
    """Return normalized material names in `usd_path` whose `UsdPreviewSurface.inputs:occlusion` connects to a valid existing texture."""
    if not usd_path.is_file():
        return set()
    try:
        from pxr import Usd, UsdShade
    except Exception:
        return set()

    import re as _re

    def _norm_m(s: str) -> str:
        return _re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_").lower()

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return set()

    valid_occ: set[str] = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        bname_attr = prim.GetAttribute("userProperties:blender:data_name")
        bname = str(bname_attr.Get()) if (bname_attr and bname_attr.HasValue()) else prim.GetName()
        for child in prim.GetChildren():
            sh = UsdShade.Shader(child)
            if not sh or sh.GetIdAttr().Get() != "UsdPreviewSurface":
                continue
            occ_in = sh.GetInput("occlusion")
            if not occ_in or not occ_in.HasConnectedSource():
                continue
            src_info = occ_in.GetConnectedSource()
            if not src_info:
                continue
            src_sh = UsdShade.Shader(src_info[0].GetPrim())
            f_in = src_sh.GetInput("file") if src_sh else None
            asset_path = f_in.Get() if f_in else None
            rel = str(asset_path.path) if asset_path else ""
            if rel:
                resolved = (usd_path.parent / rel).resolve()
                if resolved.is_file() and resolved.stat().st_size > 0:
                    valid_occ.add(_norm_m(bname))
                    valid_occ.add(_norm_m(prim.GetName()))
    return valid_occ


def _ensure_gltf_output_group():
    ng = bpy.data.node_groups.get("glTF Material Output")
    if ng is None:
        ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    existing = {s.name for s in ng.interface.items_tree if getattr(s, "in_out", None) == "INPUT"}
    if "Occlusion" not in existing:
        ng.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    if "Thickness" not in existing:
        ng.interface.new_socket("Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    return ng


def _make_engine_material(name: str, tex_map: dict[str, str], engine: str, scalars: dict | None = None) -> bpy.types.Material:
    """Create a clean Principled BSDF material wired to the engine-packed PNG files, including glTF extensions."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    sc = scalars or {}

    def _load_tex(path_str: str | None, non_color: bool = False):
        if not path_str or not Path(path_str).is_file():
            return None
        img = bpy.data.images.load(str(Path(path_str).resolve()), check_existing=True)
        if non_color:
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        return tex

    alb = _load_tex(tex_map.get("albedo"), non_color=False)
    if alb:
        nt.links.new(alb.outputs["Color"], bsdf.inputs["Base Color"])

    nrm_key = "normal_dx" if engine == "unreal" else "normal"
    nrm = _load_tex(tex_map.get(nrm_key) or tex_map.get("normal"), non_color=True)
    if nrm:
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nrm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    gltf_out = None
    if tex_map.get("orm") or tex_map.get("ao") or tex_map.get("thickness"):
        gltf_out = nt.nodes.new("ShaderNodeGroup")
        gltf_out.node_tree = _ensure_gltf_output_group()

    if engine in ("unreal", "godot") and tex_map.get("orm"):
        orm = _load_tex(tex_map.get("orm"), non_color=True)
        if orm:
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(orm.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
            if gltf_out is not None:
                nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])
    elif engine == "unity" and tex_map.get("metallic_smoothness"):
        ms = _load_tex(tex_map.get("metallic_smoothness"), non_color=True)
        if ms:
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(ms.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
            inv = nt.nodes.new("ShaderNodeMath")
            inv.operation = "SUBTRACT"
            inv.inputs[0].default_value = 1.0
            nt.links.new(ms.outputs["Alpha"], inv.inputs[1])
            nt.links.new(inv.outputs["Value"], bsdf.inputs["Roughness"])
        ao_t = _load_tex(tex_map.get("ao"), non_color=True)
        if ao_t and gltf_out is not None:
            nt.links.new(ao_t.outputs["Color"], gltf_out.inputs["Occlusion"])
    else:
        rg = _load_tex(tex_map.get("roughness"), non_color=True)
        if rg:
            nt.links.new(rg.outputs["Color"], bsdf.inputs["Roughness"])
        mt = _load_tex(tex_map.get("metallic"), non_color=True)
        if mt:
            nt.links.new(mt.outputs["Color"], bsdf.inputs["Metallic"])
        ao_t = _load_tex(tex_map.get("ao"), non_color=True)
        if ao_t and gltf_out is not None:
            nt.links.new(ao_t.outputs["Color"], gltf_out.inputs["Occlusion"])

    # Extended channels -> glTF 2.0 extensions (KHR_materials_emissive_strength, transmission, volume, ior)
    em = _load_tex(tex_map.get("emission"), non_color=False)
    if em:
        nt.links.new(em.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = max(float(sc.get("emission_strength", 1.0)), 1.0)

    tr = _load_tex(tex_map.get("transmission"), non_color=True)
    if tr:
        nt.links.new(tr.outputs["Color"], bsdf.inputs["Transmission Weight"])
        bsdf.inputs["IOR"].default_value = float(sc.get("ior", 1.45))

    tk = _load_tex(tex_map.get("thickness"), non_color=True)
    if tk and gltf_out is not None:
        sep_tk = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tk.outputs["Color"], sep_tk.inputs["Color"])
        nt.links.new(sep_tk.outputs["Green"], gltf_out.inputs["Thickness"])
        vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
        ac = sc.get("attenuation_color") or [1.0, 1.0, 1.0]
        vol.inputs["Color"].default_value = (float(ac[0]), float(ac[1]), float(ac[2]), 1.0)
        vol.inputs["Density"].default_value = 1.0 / max(float(sc.get("attenuation_distance", 0.5)), 0.05)
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    return mat


def _verify_reimport(
    file_path: Path,
    fmt: str,
    expected_tris: int,
    expected_longest: float,
    expected_lod_count: int,
    expected_textures: list[str],
    exclude_collider_tokens: tuple[str, ...] = ("UCX_", "_Collider", "-convcolonly"),
    *,
    expected_size: list[float] | None = None,
    expected_names: list[str] | None = None,
    expected_material_count: int | None = None,
    expected_tex_ref_count: int | None = None,
    explained_unsupported_tex_refs: int = 0,
    explained_unsupported_maps: list[dict] | None = None,
    format_notices: list[str] | None = None,
) -> dict:
    """Re-import an exported file in a fresh empty Blender scene and verify tris, scale, axes, names, materials, texture refs, and LOD count."""
    import math as _math
    import re as _re

    reasons: list[str] = []
    if not file_path.is_file() or file_path.stat().st_size == 0:
        return {"passed": False, "reason": f"导出文件不存在或为空：{file_path.name}"}

    missing_tex = [t for t in expected_textures if not (Path(t).is_file() and Path(t).stat().st_size > 0)]
    if missing_tex:
        reasons.append(f"缺少贴图文件：{', '.join(Path(t).name for t in missing_tex)}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        if fmt == "glb":
            bpy.ops.import_scene.gltf(filepath=str(file_path))
        elif fmt == "fbx":
            bpy.ops.import_scene.fbx(filepath=str(file_path))
        elif fmt == "obj":
            bpy.ops.wm.obj_import(filepath=str(file_path))
        elif fmt == "usd":
            bpy.ops.wm.usd_import(filepath=str(file_path))
        elif fmt == "blend":
            bpy.ops.wm.open_mainfile(filepath=str(file_path))
        else:
            return {"passed": False, "reason": f"未知格式：{fmt}"}
    except Exception as exc:
        return {"passed": False, "reason": f"重导 {fmt.upper()} 失败：{exc}"}

    bpy.context.view_layer.update()
    all_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]

    # USD prim names cannot contain "-", so the exporter writes "-convcolonly" as "_convcolonly";
    # compare names with "-" folded to "_" or the collider is counted as visible geometry.
    def _norm(name: str) -> str:
        return _re.sub(r"\.\d{3}$", "", name.strip()).lower().replace("-", "_")

    collider_tokens = tuple(_norm(tok) for tok in exclude_collider_tokens)
    visual_meshes = [o for o in all_meshes if not any(tok in _norm(o.name) for tok in collider_tokens)]
    if not visual_meshes:
        return {"passed": False, "reason": f"重导 {fmt.upper()} 后场景中没有任何可见网格"}

    stats = _mesh_stats(visual_meshes)
    re_tris = int(stats["triangles"])
    re_longest = float(stats["longest"])
    re_size = [float(v) for v in stats["bounds"]["size"]]
    # Detect LOD meshes
    lod_objs = [o for o in visual_meshes if "_lod" in o.name.lower()]
    re_lod_count = len(lod_objs) if lod_objs else 1

    # Inspect re-imported names, node scales, material slots, and active semantic PBR texture references
    re_names = [o.name for o in visual_meshes]
    re_norm_names = {_norm(n) for n in re_names}
    re_mat_names = sorted({s.material.name for o in visual_meshes for s in o.material_slots if s.material})
    re_tex_refs, re_tex_by_role = _count_object_texture_channels(visual_meshes)
    if fmt == "usd":
        # Blender's USD importer drops UsdPreviewSurface.inputs:occlusion because Principled BSDF has no Occlusion input;
        # inspect the exported USD stage directly via OpenUSD to verify inputs:occlusion + its texture file survived.
        usd_occ_mats = _inspect_usd_file_occlusion_materials(file_path)
        if usd_occ_mats:
            for o in visual_meshes:
                for s in o.material_slots:
                    m = s.material
                    if not m:
                        continue
                    ch = _inspect_material_texture_channels(m)
                    if "occlusion" not in ch and _re.sub(r"[^A-Za-z0-9]+", "_", m.name).strip("_").lower() in usd_occ_mats:
                        re_tex_refs += 1
                        re_tex_by_role["occlusion"] = re_tex_by_role.get("occlusion", 0) + 1
    re_scales = [[round(float(v), 5) for v in o.scale] for o in visual_meshes]
    max_node_scale_err = max((max(abs(v - 1.0) for v in sc) for sc in re_scales), default=0.0)

    tri_err = abs(re_tris - expected_tris) / float(max(1, expected_tris))
    if tri_err > 0.01:
        reasons.append(f"三角面数核对超差：期望 {expected_tris}，重导 {re_tris}（偏差 {tri_err * 100:.2f}% > 1%）")

    dim_err = abs(re_longest - expected_longest) / float(max(1e-6, expected_longest))
    if dim_err > 0.005:
        reasons.append(f"包围盒尺寸核对超差：期望 {expected_longest:.4f}m，重导 {re_longest:.4f}m（偏差 {dim_err * 100:.2f}% > 0.5%）")

    if expected_size and len(expected_size) == 3:
        axis_errs = [
            abs(re_size[i] - float(expected_size[i])) / max(float(expected_size[i]), 1e-4)
            for i in range(3)
        ]
        if max(axis_errs) > 0.01:
            reasons.append(
                f"各轴尺寸核对超差（可能轴向翻转）：期望 {[round(float(v), 4) for v in expected_size]}，重导 {[round(v, 4) for v in re_size]}"
            )

    if max_node_scale_err > 0.001:
        reasons.append(f"重导节点未保持单位缩放（最大偏差 {max_node_scale_err:.4f} > 0.001）")

    if expected_names:
        exp_norm = {_norm(n) for n in expected_names}
        missing_n = sorted(exp_norm - re_norm_names)
        if missing_n:
            reasons.append(f"重导丢失节点名称：{', '.join(missing_n[:4])}")

    if expected_material_count is not None and len(re_mat_names) < int(expected_material_count):
        reasons.append(f"重导材质槽数量不足：期望 {expected_material_count}，重导 {len(re_mat_names)}")

    exp_supported_tex = max(0, int(expected_tex_ref_count or 0) - int(explained_unsupported_tex_refs or 0))
    if expected_tex_ref_count is not None and exp_supported_tex > 0:
        min_req = int(_math.ceil(exp_supported_tex * 0.90))
        if re_tex_refs < min_req:
            reasons.append(
                f"重导材质丢失贴图引用：格式支持 {exp_supported_tex} 处，重导保留 {re_tex_refs} 处（低于 90% 阈值 {min_req}）"
            )

    if re_lod_count != expected_lod_count:
        reasons.append(f"LOD 数量核对不符：期望 {expected_lod_count}，重导 {re_lod_count}")
    if int(stats.get("ngons", 0)) > 0:
        reasons.append(f"交付网格包含 {stats['ngons']} 个 N-gon（>4 边面）")

    # Check Unreal FBX LodGroup preservation when applicable
    has_lod_group = any(
        o.type == "EMPTY" and str(o.get("fbx_type", "")).lower() == "lodgroup"
        for o in bpy.context.scene.objects
    )

    return {
        "passed": len(reasons) == 0,
        "reimportedTriangles": re_tris,
        "reimportedLongest": round(re_longest, 5),
        "reimportedSize": [round(v, 5) for v in re_size],
        "reimportedLodCount": re_lod_count,
        "reimportedNames": re_names,
        "reimportedMaterials": re_mat_names,
        "reimportedTextureRefs": re_tex_refs,
        "reimportedTextureChannels": re_tex_by_role,
        "explainedUnsupportedTextureRefs": int(explained_unsupported_tex_refs or 0),
        "explainedUnsupportedMaps": list(explained_unsupported_maps or []),
        "notices": list(format_notices or []),
        "reimportedNodeScales": re_scales,
        "ngons": int(stats.get("ngons", 0)),
        "hasLodGroup": has_lod_group,
        "texturesVerified": len(expected_textures) - len(missing_tex),
        "reason": "；".join(reasons) if reasons else None,
    }


def _run_prepare(src_path: Path, spec: dict) -> dict:
    _load_source(src_path)
    objs = _scene_mesh_objects()
    if not objs:
        raise ValueError("No mesh objects found in scene")

    raw_tl = spec.get("target_length")
    target_len = float(raw_tl) if raw_tl is not None else None
    final_longest = _bake_world_transforms_and_normalize(objs, target_len)

    if bool(spec.get("optimize_quads", False)):
        kit_dir = str(Path(__file__).resolve().parent)
        if kit_dir not in sys.path:
            sys.path.insert(0, kit_dir)
        try:
            from assetstudio_topo_optimizer import optimize_quad_topology

            for o in objs:
                optimize_quad_topology(o, fair_iters=4, equalize_iters=3)
        except Exception:
            pass

    stats = _mesh_stats(objs)
    raw_tex = _extract_raw_textures(objs, Path(spec["raw_tex_dir"])) if spec.get("raw_tex_dir") else {}

    work_blend = Path(spec["work_blend_path"])
    work_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(work_blend))

    if spec.get("preview_glb_path"):
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(spec["preview_glb_path"]),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_apply=True,
            export_normals=True,
            export_tangents=True,
            export_extras=True,
            export_materials="EXPORT",
        )

    return {
        "ok": True,
        "stage": "prepare",
        "workBlendPath": str(work_blend),
        "finalLongest": round(final_longest, 5),
        "lod0": stats,
        "rawTextures": raw_tex,
    }


def _run_export(work_blend: Path, spec: dict) -> dict:
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    base_name = str(spec.get("base_name") or "Asset")
    engines = list(spec.get("engines") or ["generic"])
    formats = list(spec.get("formats") or ["glb", "fbx", "obj", "usd", "blend"])
    lod_ratios = [float(r) for r in (spec.get("lod_ratios") or [1.0, 0.5, 0.25, 0.1])]
    do_collision = bool(spec.get("collision", True))
    collider_max_faces = int(spec.get("collider_max_faces", 64))
    packed_textures = dict(spec.get("packed_textures") or {})

    # First read LOD0 baseline stats from work_blend
    _load_source(work_blend)
    orig_objs = _scene_mesh_objects()
    if not orig_objs:
        raise ValueError("work_blend has no mesh objects")
    lod0_stats = _mesh_stats(orig_objs)
    exp_longest = float(lod0_stats["longest"])

    deliverables: list[dict] = []
    any_failed = False

    for engine in engines:
        tex_map = dict(packed_textures.get(engine) or packed_textures.get("generic") or {})
        tex_sets = list(tex_map.get("sets") or [])
        if len(tex_sets) > 1:
            tex_paths = [
                str(p)
                for s_entry in tex_sets
                for k, p in (s_entry.get("files") or {}).items()
                if p
            ]
        else:
            tex_paths = [str(p) for k, p in tex_map.items() if k != "sets" and isinstance(p, str) and p]

        for fmt in formats:
            # Reload clean LOD0 work_blend before building each (engine, format) package
            _load_source(work_blend)
            src_objs = _scene_mesh_objects()
            raw_scalars = dict(spec.get("raw_scalars") or {})
            if len(tex_sets) > 1:
                set_mats = [
                    _make_engine_material(
                        f"{base_name}_{engine}_Set{si}_Mat",
                        s_entry.get("files") or {},
                        engine,
                        scalars=s_entry.get("scalars") or raw_scalars,
                    )
                    for si, s_entry in enumerate(tex_sets)
                ]
                orig_name_to_set: dict[str, int] = {}
                for si, s_entry in enumerate(tex_sets):
                    for mn in s_entry.get("materials") or ():
                        orig_name_to_set[str(mn)] = si
            else:
                set_mats = [_make_engine_material(f"{base_name}_{engine}_Mat", tex_map, engine, scalars=raw_scalars)]
                orig_name_to_set = {}

            # Decide which LOD ratios apply for this (engine, format)
            if fmt == "obj" or engine == "godot":
                eff_ratios = [1.0]
            else:
                eff_ratios = list(lod_ratios)

            lod_meshes: list[bpy.types.Object] = []
            for li, ratio in enumerate(eff_ratios):
                lm = _make_joined_lod(src_objs, f"{base_name}_LOD{li}", ratio)
                if len(set_mats) == 1:
                    lm.data.materials.clear()
                    lm.data.materials.append(set_mats[0])
                else:
                    # Preserve every texture set's material assignment on joined LOD meshes (never silently merge!)
                    old_mats = list(lm.data.materials)
                    slot_to_set = [orig_name_to_set.get(m.name, 0) if m else 0 for m in old_mats]
                    poly_sets = [slot_to_set[p.material_index] if p.material_index < len(slot_to_set) else 0 for p in lm.data.polygons]
                    lm.data.materials.clear()
                    for sm in set_mats:
                        lm.data.materials.append(sm)
                    for p, si in zip(lm.data.polygons, poly_sets):
                        p.material_index = si
                lod_meshes.append(lm)

            # Build colliders when enabled & supported by engine/format
            colliders: list[bpy.types.Object] = []
            if do_collision and fmt != "obj" and engine in ("unreal", "unity", "godot"):
                for ci, so in enumerate(src_objs):
                    if engine == "unreal":
                        cname = f"UCX_{base_name}_LOD0_{ci:02d}"
                    elif engine == "unity":
                        cname = f"{base_name}_{ci:02d}_Collider" if len(src_objs) > 1 else f"{base_name}_Collider"
                    else:
                        cname = f"{base_name}_{ci:02d}-convcolonly" if len(src_objs) > 1 else f"{base_name}-convcolonly"
                    colliders.append(_build_convex_collider(so, cname, collider_max_faces))

            # Remove the original unjoined LOD0 source objects
            for so in src_objs:
                bpy.data.objects.remove(so, do_unlink=True)

            # Unreal FBX LOD Group parent
            export_objs: list[bpy.types.Object] = list(lod_meshes) + list(colliders)
            if engine == "unreal" and fmt == "fbx" and len(lod_meshes) > 1:
                lod_grp = bpy.data.objects.new(f"LODGroup_{base_name}", None)
                lod_grp["fbx_type"] = "LodGroup"
                bpy.context.collection.objects.link(lod_grp)
                for lm in lod_meshes:
                    lm.parent = lod_grp
                export_objs.insert(0, lod_grp)

            bpy.context.view_layer.update()
            exp_visual_stats = _mesh_stats(lod_meshes)
            exp_tris = int(exp_visual_stats["triangles"])
            exp_size = list(exp_visual_stats["bounds"]["size"])
            exp_names = [o.name for o in lod_meshes]
            exp_mat_cnt = len({s.material.name for o in lod_meshes for s in o.material_slots if s.material})
            exp_tex_refs, exp_tex_roles = _count_object_texture_channels(lod_meshes)

            ext = "usdc" if fmt == "usd" else fmt
            eng_dir = out_dir / engine
            eng_dir.mkdir(parents=True, exist_ok=True)
            out_file = eng_dir / f"{base_name}_{engine}.{ext}"

            prep_tmp_dir = work_blend.parent / f"_exp_tex_{engine}_{fmt}"
            prep_info = _prepare_materials_for_export(lod_meshes, fmt, prep_tmp_dir)

            bpy.ops.object.select_all(action="DESELECT")
            for o in export_objs:
                o.select_set(True)
            bpy.context.view_layer.objects.active = lod_meshes[0]

            export_err = None
            try:
                if fmt == "glb":
                    bpy.ops.export_scene.gltf(
                        filepath=str(out_file),
                        export_format="GLB",
                        use_selection=True,
                        export_yup=True,
                        export_apply=True,
                        export_normals=True,
                        export_tangents=True,
                        export_materials="EXPORT",
                    )
                elif fmt == "fbx":
                    if engine == "unreal":
                        ax_fwd, ax_up = "X", "Z"
                    elif engine == "unity":
                        ax_fwd, ax_up = "-Z", "Y"
                    else:
                        ax_fwd, ax_up = "-Y", "Z"
                    bpy.ops.export_scene.fbx(
                        filepath=str(out_file),
                        use_selection=True,
                        use_custom_props=True,
                        axis_forward=ax_fwd,
                        axis_up=ax_up,
                        global_scale=1.0,
                        apply_scale_options="FBX_SCALE_NONE",
                        mesh_smooth_type="FACE",
                        use_tspace=True,
                        path_mode="COPY",
                        embed_textures=True,
                    )
                elif fmt == "obj":
                    bpy.ops.wm.obj_export(
                        filepath=str(out_file),
                        export_selected_objects=True,
                        export_materials=True,
                        export_uv=True,
                        export_normals=True,
                    )
                elif fmt == "usd":
                    bpy.ops.wm.usd_export(
                        filepath=str(out_file),
                        selected_objects_only=True,
                        export_materials=True,
                        export_uvmaps=True,
                        export_normals=True,
                    )
                    _patch_usd_occlusion_maps(out_file, prep_info["usdOcclusionBindings"])
                elif fmt == "blend":
                    bpy.ops.wm.save_as_mainfile(filepath=str(out_file))
                else:
                    export_err = f"不支持的导出格式：{fmt}"
            except Exception as exc:
                export_err = f"导出 {engine}/{fmt} 失败：{exc}"

            if export_err:
                any_failed = True
                if out_file.exists():
                    out_file.unlink(missing_ok=True)
                deliverables.append({
                    "engine": engine,
                    "format": fmt,
                    "path": None,
                    "triangles": exp_tris,
                    "lodCount": len(lod_meshes),
                    "colliderCount": len(colliders),
                    "passed": False,
                    "check": {"passed": False, "reason": export_err},
                })
                continue

            check = _verify_reimport(
                out_file,
                fmt,
                expected_tris=exp_tris,
                expected_longest=exp_longest,
                expected_lod_count=len(lod_meshes),
                expected_textures=tex_paths,
                expected_size=exp_size,
                expected_names=exp_names if fmt != "obj" else None,
                expected_material_count=exp_mat_cnt,
                expected_tex_ref_count=exp_tex_refs if fmt in ("glb", "fbx", "usd", "blend") else None,
                explained_unsupported_tex_refs=prep_info["explainedUnsupportedCount"] if fmt in ("glb", "fbx", "usd", "blend") else 0,
                explained_unsupported_maps=prep_info["explainedUnsupportedMaps"],
                format_notices=prep_info["notices"],
            )
            if not check.get("passed"):
                any_failed = True
                out_file.unlink(missing_ok=True)
                deliverables.append({
                    "engine": engine,
                    "format": fmt,
                    "path": None,
                    "triangles": exp_tris,
                    "lodCount": len(lod_meshes),
                    "colliderCount": len(colliders),
                    "notices": prep_info["notices"],
                    "passed": False,
                    "check": check,
                })
            else:
                deliverables.append({
                    "engine": engine,
                    "format": fmt,
                    "path": str(out_file),
                    "sizeBytes": out_file.stat().st_size,
                    "triangles": exp_tris,
                    "lod0Triangles": int(lod0_stats["triangles"]),
                    "lod0QuadRatio": float(lod0_stats["quadRatio"]),
                    "lodCount": len(lod_meshes),
                    "colliderCount": len(colliders),
                    "textures": tex_map,
                    "notices": prep_info["notices"],
                    "passed": True,
                    "check": check,
                })

    return {
        "ok": not any_failed,
        "stage": "export",
        "lod0": lod0_stats,
        "files": deliverables,
    }


def main() -> int:
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Missing '--' separator in blender_deliver.py arguments")
    args = argv[argv.index("--") + 1 :]
    if len(args) < 3:
        raise RuntimeError("Usage: blender_deliver.py -- <source_path> <spec_json> <out_meta_json>")
    src_path = Path(args[0])
    spec = json.loads(Path(args[1]).read_text(encoding="utf-8"))
    out_meta = Path(args[2])

    stage = str(spec.get("stage") or "prepare").strip().lower()
    if stage == "prepare":
        res = _run_prepare(src_path, spec)
    elif stage == "export":
        res = _run_export(src_path, spec)
    else:
        raise ValueError(f"Unknown blender_deliver stage: {stage!r}")

    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BLENDER_DELIVER_OK:", json.dumps({"stage": stage, "ok": res.get("ok")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        sys.exit(1)
