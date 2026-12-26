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


def colors_of_points(engine: str) -> str:
    """How an FBX for this engine says the colours of points. Unity and Unreal calculate with the numbers as they stand in the file."""
    return "LINEAR" if engine in ("unity", "unreal") else "SRGB"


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


def _bake_transform(mesh: bpy.types.Mesh, matrix: Matrix) -> None:
    """Put a transform into the mesh. A mirroring one turns its faces over; they and the normals look out again afterwards."""
    if matrix.determinant() >= 0:
        mesh.transform(matrix)
        return
    own = None
    if mesh.has_custom_normals:
        turned = matrix.to_3x3().inverted_safe().transposed()
        own = mesh.attributes.new("__own_normals", "FLOAT_VECTOR", "CORNER").name
        mesh.attributes[own].data.foreach_set("vector", [c for corner in mesh.corner_normals for c in (turned @ corner.vector).normalized()])
    mesh.transform(matrix)
    mesh.flip_normals()  # the corners of a face change places, and what they hold with them
    if own:
        mesh.normals_split_custom_set([corner.vector[:] for corner in mesh.attributes[own].data])
        mesh.attributes.remove(mesh.attributes[own])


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
        _bake_transform(o.data, o.matrix_world)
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
    col_obj["assetstudio_collider"] = True
    me["assetstudio_collider"] = True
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


def _give_every_part_colors(meshes: list[bpy.types.Mesh]) -> str | None:
    """A joined mesh shows one set of point colours. Where a part has some, all get one of that name, white where there was none.
    Returns the name."""
    used = {mesh: mesh.color_attributes[mesh.color_attributes.render_color_index].name for mesh in meshes if mesh.color_attributes.render_color_index >= 0}
    if not used:
        return None
    name = next(iter(used.values()))
    for mesh in meshes:
        own = used.get(mesh)
        if own != name and name in mesh.attributes:
            mesh.attributes[name].name = f"{name} of its own"
        if own is None:
            mesh.color_attributes.new(name, "FLOAT_COLOR", "CORNER").data.foreach_set("color", [1.0] * (4 * len(mesh.loops)))
        elif own != name:
            mesh.attributes[own].name = name
    return name


def _make_joined_lod(src_objs: list[bpy.types.Object], name: str, ratio: float) -> bpy.types.Object:
    """Duplicate LOD0 meshes, join into one clean LOD mesh, and apply Decimate when ratio < 1.0."""
    dups: list[bpy.types.Object] = []
    for o in src_objs:
        me_copy = o.data.copy()
        dup = bpy.data.objects.new(f"__tmp_{name}_{o.name}", me_copy)
        dup.matrix_world = o.matrix_world.copy()
        bpy.context.collection.objects.link(dup)
        dups.append(dup)

    colors = _give_every_part_colors([d.data for d in dups])
    bpy.ops.object.select_all(action="DESELECT")
    for d in dups:
        d.select_set(True)
    bpy.context.view_layer.objects.active = dups[0]
    if len(dups) > 1:
        bpy.ops.object.join()
    lod_obj = bpy.context.active_object
    if colors:  # joining does not say which ones materials show
        shown = lod_obj.data.color_attributes
        shown.active_color_index = shown.render_color_index = shown.find(colors)
    lod_obj.name = name
    lod_obj.data.name = name

    if ratio < 0.999:
        mod = lod_obj.modifiers.new("LodDecimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.02, min(0.99, float(ratio)))
        bpy.ops.object.modifier_apply(modifier=mod.name)

    return lod_obj


def _multiplied_with(node) -> tuple[float, float, float]:
    """The constant that a node multiplies a picture with, as the glTF importer writes a factor."""
    if node.type == "MATH" and node.operation == "MULTIPLY":
        return (next((float(i.default_value) for i in node.inputs[:2] if not i.is_linked), 1.0),) * 3
    if node.type == "MIX" and node.data_type == "RGBA" and node.blend_type == "MULTIPLY" and node.inputs["Factor"].default_value == 1.0:
        return next((tuple(float(c) for c in i.default_value[:3]) for i in node.inputs[6:8] if not i.is_linked), (1.0, 1.0, 1.0))
    return 1.0, 1.0, 1.0


def _trace_socket_image(sock, *, max_depth: int = 4) -> dict | None:
    """Trace upstream from a shader input socket to find its `TEX_IMAGE`, channel ('rgb'|'r'|'g'|'b'|'a'), invert flag, and the numbers
    it is multiplied with (`factor`, one for each of red, green and blue)."""
    if sock is None or not getattr(sock, "is_linked", False):
        return None
    visited = set()
    # State: (socket, channel, invert, depth, factor)
    stack = [(sock, "rgb", False, 0, (1.0, 1.0, 1.0))]
    while stack:
        cur_sock, chan, inv, depth, factor = stack.pop()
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
                    "factor": factor,
                    "direct": (depth == 0 and eff_chan == "rgb" and not inv),
                }
            if node.type in ("SEPARATE_COLOR", "SEPRGB"):
                ch_map = {"Red": "r", "Green": "g", "Blue": "b", "R": "r", "G": "g", "B": "b"}
                next_chan = ch_map.get(out_sock.name, chan)
                inp = node.inputs.get("Color") or (node.inputs[0] if node.inputs else None)
                if inp is not None:
                    stack.append((inp, next_chan, inv, depth + 1, factor))
            elif node.type == "MATH" and getattr(node, "operation", "") == "SUBTRACT":
                # Detect `1.0 - smoothness` inversion pattern used by Unity MetallicSmoothness
                if len(node.inputs) >= 2 and not node.inputs[0].is_linked and abs(float(node.inputs[0].default_value) - 1.0) < 1e-3 and node.inputs[1].is_linked:
                    stack.append((node.inputs[1], chan, not inv, depth + 1, factor))
            elif node.type == "INVERT":
                inp = node.inputs.get("Color") or (node.inputs[1] if len(node.inputs) > 1 else None)
                if inp is not None:
                    stack.append((inp, chan, not inv, depth + 1, factor))
            elif node.type in ("NORMAL_MAP", "BUMP"):
                inp = node.inputs.get("Color") or node.inputs.get("Height")
                if inp is not None:
                    stack.append((inp, chan, inv, depth + 1, factor))
            else:
                more = _multiplied_with(node)
                for inp in node.inputs:
                    if inp.is_linked:
                        stack.append((inp, chan, inv, depth + 1, tuple(a * b for a, b in zip(factor, more))))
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


def _slots_in_use(o: bpy.types.Object) -> list[bpy.types.MaterialSlot]:
    """The material slots that a face has. A level with less detail loses small surfaces, and a file does not keep what is on none."""
    at = [0] * len(o.data.polygons)
    o.data.polygons.foreach_get("material_index", at)
    last = len(o.material_slots) - 1
    return [o.material_slots[i] for i in sorted({min(i, last) for i in at})] if last >= 0 else []


def _count_object_texture_channels(objs: list[bpy.types.Object]) -> tuple[int, dict[str, int]]:
    """Count total semantic PBR texture bindings across all material slots on `objs` that a face has."""
    total = 0
    by_role: dict[str, int] = {}
    for o in objs:
        for s in _slots_in_use(o):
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
    cache: dict[tuple, bpy.types.Image],
    factor: tuple[float, ...] = (1.0, 1.0, 1.0),
) -> bpy.types.Image | None:
    """Extract a single channel (optionally inverted) from a Blender Image into a cached Non-Color grayscale PNG, or, for `rgb`, the
    colours with their alpha. `factor` is worked in: a file that takes one picture and nothing beside it would lose that."""
    import re as _re
    import numpy as _np

    key = (img.name, channel, bool(invert), factor)
    if key in cache:
        return cache[key]

    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return None
    buf = _np.empty(w * h * 4, dtype=_np.float32)
    img.pixels.foreach_get(buf)
    out_rgba = buf.reshape(h, w, 4)
    # This is a private snapshot. A second full float RGBA array would
    # allocate another 256 MiB for every 4K scalar channel we unpack.
    if channel == "rgb":
        out_rgba[:, :, 3] *= factor[3]
        for at, times in enumerate(factor[:3]):  # colours are multiplied as light; the numbers of a picture are not that
            part = out_rgba[:, :, at]
            part[:] = _np.where(part <= 0.04045, part / 12.92, ((part + 0.055) / 1.055) ** 2.4) * times
            part[:] = _np.where(part <= 0.0031308, part * 12.92, 1.055 * _np.maximum(part, 0.0031308) ** (1 / 2.4) - 0.055)
    else:
        gray = out_rgba[:, :, {"r": 0, "g": 1, "b": 2, "a": 3}[channel]].copy()
        if invert:
            _np.subtract(1.0, gray, out=gray)
        gray *= factor[0]
        out_rgba[:, :, :3] = gray[:, :, None]
        out_rgba[:, :, 3] = 1.0
        del gray

    safe_stem = _re.sub(r"[^A-Za-z0-9_-]", "_", Path(img.name).stem).strip("_")[:40] or "tex"
    suffix = f"{channel}{'_inv' if invert else ''}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # A number, for two pictures can have the same beginning, and a file that was read already is not read again.
    dst = cache_dir / f"{len(cache):03d}_{safe_stem}_{suffix}.png"

    tmp_im = bpy.data.images.new(f"__tmp_{safe_stem}_{suffix}", width=w, height=h, alpha=channel == "rgb")
    try:
        tmp_im.pixels.foreach_set(out_rgba.ravel())
        del out_rgba, buf
        tmp_im.filepath_raw = str(dst)
        tmp_im.file_format = "PNG"
        tmp_im.save()
    finally:
        bpy.data.images.remove(tmp_im)

    loaded = bpy.data.images.load(str(dst.resolve()), check_existing=True)
    if channel != "rgb":
        loaded.colorspace_settings.name = "Non-Color"
    cache[key] = loaded
    return loaded


def _unlit(nt) -> tuple | None:
    """Where a material that no light falls on, as the glTF importer builds it, takes its colour from, and how much of it is seen (None
    if all of it is). None for another material."""
    glow = next((n for n in nt.nodes if n.type == "EMISSION"), None)
    top = next((link.from_node for n in nt.nodes if n.type == "OUTPUT_MATERIAL" for link in n.inputs["Surface"].links), None)
    if glow is None or top is None or top.type != "MIX_SHADER":
        return None
    # The last one mixes by what is seen, or, where all is, by whether a camera looks.
    looks = any(link.from_node.type == "LIGHT_PATH" for link in top.inputs["Fac"].links)
    return glow.inputs["Color"], None if looks else top.inputs["Fac"]


def _lit(nt) -> bpy.types.Node | None:
    """Gives a material that no light falls on, which only a GLB can say, the surface that glTF names for programs that do not know it,
    with its own colours and holes."""
    own = _unlit(nt)
    if own is None:
        return None
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value, bsdf.inputs["Roughness"].default_value = 0.0, 0.9
    for old, new in zip(own, (bsdf.inputs["Base Color"], bsdf.inputs["Alpha"])):
        if old is not None:
            new.default_value = old.default_value
            for link in list(old.links):
                nt.links.new(link.from_socket, new)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    _drop_unused_nodes(nt)
    return bsdf


def _prepare_materials_for_export(
    objs: list[bpy.types.Object],
    fmt: str,
    tmp_tex_dir: Path,
) -> dict:
    """Adapt Blender material node graphs before export so every format-supported map survives round-trip.

    - FBX: Connect colours directly, with the factor of the material worked in, and the holes of a cut-out. Unpack packed ORM / MetallicSmoothness channels (`Separate Color` / `1-Alpha`) into direct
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
    channel_cache: dict[tuple, bpy.types.Image] = {}

    # Count slot usage per material so explained unsupported ref count matches per-slot accounting
    mat_slot_counts: dict[str, int] = {}
    unique_mats: list[bpy.types.Material] = []
    seen_m: set[str] = set()
    for o in objs:
        for s in _slots_in_use(o):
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
        if bsdf is None and fmt in ("fbx", "usd"):
            bsdf = _lit(nt)
        if bsdf is None:
            continue
        chans = _inspect_material_texture_channels(mat)

        if fmt == "fbx":
            # Blender's FBX writer expects a direct image connection. A glTF importer
            # inserts multiply nodes for a factor and for COLOR_0. That colour is
            # exported as a vertex layer alongside the actual base image.
            holes = chans["alpha"] if chans.get("alpha", {}).get("channel") == "a" else None
            for role, sock_name in (("base_color", "Base Color"), ("emission", "Emission Color")):
                info = chans.get(role)
                if not info or info["channel"] != "rgb" or info["invert"]:
                    continue
                pierced = holes and role == "base_color" and holes["image"] == info["image"]
                times = (*info["factor"], holes["factor"][0] if pierced else 1.0)
                shown = info["image"] if times == (1.0,) * 4 else _extract_image_channel_png(info["image"], "rgb", False, tmp_tex_dir, channel_cache, times)
                if shown is not None and not (info["direct"] and shown == info["image"]):
                    tex = _picture_like(nt, info["node"], shown)
                    nt.links.new(tex.outputs["Color"], bsdf.inputs[sock_name])
                    if pierced:
                        holes["node"] = tex
            if holes:
                nt.links.new(holes["node"].outputs["Alpha"], bsdf.inputs["Alpha"])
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
                    info["factor"],
                )
                if unpacked is None:
                    continue
                sock = bsdf.inputs.get(sock_name)
                if sock is None:
                    continue
                for lnk in list(sock.links):
                    nt.links.remove(lnk)
                nt.links.new(_picture_like(nt, info["node"], unpacked).outputs["Color"], sock)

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
                    r_info["factor"],
                )
                if unpacked is not None:
                    sock = bsdf.inputs.get("Roughness")
                    if sock is not None:
                        for lnk in list(sock.links):
                            nt.links.remove(lnk)
                        nt.links.new(_picture_like(nt, r_info["node"], unpacked).outputs["Color"], sock)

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
                    r_info["factor"],
                )
                if unpacked is not None:
                    sock = bsdf.inputs.get("Roughness")
                    if sock is not None:
                        for lnk in list(sock.links):
                            nt.links.remove(lnk)
                        nt.links.new(_picture_like(nt, r_info["node"], unpacked).outputs["Color"], sock)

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


def _patch_usd_occlusion_maps(
    usd_path: Path,
    usd_occ_bindings: dict[str, dict],
    *,
    notices: list[str] | None = None,
) -> int:
    """Wire `UsdPreviewSurface.inputs:occlusion` on exported USD materials using OpenUSD (`pxr`).

    Reuses an existing ORM `UsdUVTexture` shader when present, or writes a standalone AO texture under
    `<usd_dir>/textures/` and creates a `UsdUVTexture` shader connected to the material's UV reader.
    Returns the number of USD materials patched.
    """
    if not usd_occ_bindings or not usd_path.is_file():
        return 0
    try:
        from pxr import Sdf, Usd, UsdShade
    except ImportError as exc:
        msg = f"USD AO 通道绑定失败：当前 Blender 未提供 OpenUSD (pxr) Python 模块（{exc}）"
        if notices is not None:
            notices.append(msg)
        raise RuntimeError(msg) from exc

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


def _inspect_usd_file_occlusion_materials(usd_path: Path) -> set[str] | None:
    """Return normalized material names in `usd_path` whose `UsdPreviewSurface.inputs:occlusion` connects to a valid existing texture, or None if `pxr` is unavailable."""
    if not usd_path.is_file():
        return set()
    try:
        from pxr import Usd, UsdShade
    except ImportError:
        return None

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


def _give_every_surface_a_material(objs: list[bpy.types.Object]) -> None:
    """On the mesh, where it stays when meshes are joined. One without a material gets what glTF says it looks like."""
    bare = None
    for o in objs:
        for slot in o.material_slots:
            mat = slot.material
            slot.link = "DATA"
            slot.material = mat
        if not o.data.materials:
            o.data.materials.append(None)
        for at in [i for i, m in enumerate(o.data.materials) if m is None]:
            if bare is None:
                bare = bpy.data.materials.new("Material")
                bare.use_nodes = bare.use_backface_culling = True
                bsdf = next(n for n in bare.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
                bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                bsdf.inputs["Metallic"].default_value = bsdf.inputs["Roughness"].default_value = 1.0
            o.data.materials[at] = bare


def _picture_like(nt, old: bpy.types.Node | None, img: bpy.types.Image) -> bpy.types.Node:
    """A node that shows this picture where and how another one shows its own."""
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    if old is not None:
        tex.extension, tex.interpolation = old.extension, old.interpolation
        for link in old.inputs["Vector"].links:
            nt.links.new(link.from_socket, tex.inputs["Vector"])
    return tex


def _color_of_points(sock) -> bpy.types.Node | None:
    """The node that brings the colours of points to a socket."""
    found = [sock]
    while found:
        for link in found.pop().links:
            if link.from_node.type in ("VERTEX_COLOR", "ATTRIBUTE"):
                return link.from_node
            if link.from_node.type != "TEX_IMAGE":  # what stands before one says where it lies
                found.extend(link.from_node.inputs)
    return None


def _drop_unused_nodes(nt) -> None:
    """Remove what shows nowhere any more, so that no file takes its pictures along."""
    kept = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" or (n.type == "GROUP" and not n.outputs)]
    for node in kept:
        kept.extend(n for n in (link.from_node for i in node.inputs for link in i.links) if n not in kept)
    for node in [n for n in nt.nodes if n not in kept]:
        nt.nodes.remove(node)


def _make_engine_material(name: str, look: dict, tex_map: dict[str, str], engine: str, fmt: str) -> bpy.types.Material:
    """The material of the model with the pictures that were packed for this engine in the place of its own. Those have the factors worked
    in. All else that it says (see-through, two-sided, coat, light that passes, where pictures lie) stays as it is."""
    mat = bpy.data.materials[look["materials"][0]].copy()
    mat.name = name
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if nt else None
    unlit = _unlit(nt) if nt and bsdf is None else None
    if bsdf is None and unlit is None:
        return mat
    color_in, alpha_in = unlit or (bsdf.inputs["Base Color"], bsdf.inputs["Alpha"])
    was = {role: info["node"] for role, info in _inspect_material_texture_channels(mat).items()}
    if unlit:
        was["base_color"] = (_trace_socket_image(color_in) or {}).get("node")
    points = _color_of_points(color_in)

    def show(slot: str, old: bpy.types.Node | None, non_color: bool = False):
        if not tex_map.get(slot):
            return None
        img = bpy.data.images.load(str(Path(tex_map[slot]).resolve(strict=True)), check_existing=True)
        if non_color:
            img.colorspace_settings.name = "Non-Color"
        return _picture_like(nt, old, img)

    def math(operation: str, first, second) -> bpy.types.NodeSocket:
        node = nt.nodes.new("ShaderNodeMath")
        node.operation = operation
        for value, sock in zip((first, second), node.inputs):
            if isinstance(value, float):
                sock.default_value = value
            else:
                nt.links.new(value, sock)
        return node.outputs["Value"]

    alb = show("albedo", was.get("base_color") or was.get("alpha"))
    if alb:
        color, alpha = alb.outputs["Color"], alb.outputs["Alpha"]
        if points:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            nt.links.new(color, mix.inputs[6])
            nt.links.new(points.outputs["Color"], mix.inputs[7])
            color = mix.outputs[2]
        color_in.default_value = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(color, color_in)
        if alpha_in is not None:
            for link in list(alpha_in.links):
                nt.links.remove(link)
            alpha_in.default_value = 1.0
        if look["alphaMode"] != "OPAQUE" and alpha_in is not None:
            if points:
                alpha = math("MULTIPLY", alpha, points.outputs["Alpha"])
            if look["alphaMode"] == "MASK":  # as the glTF importer builds it: 1 - (alpha < cutoff)
                alpha = math("SUBTRACT", 1.0, math("LESS_THAN", alpha, float(look["alphaCutoff"])))
            nt.links.new(alpha, alpha_in)
    if unlit:  # has no more than its colour
        _drop_unused_nodes(nt)
        return mat

    # The normals of glTF are those of OpenGL in every engine: the importer of Unreal turns green around itself.
    nrm = show("normal_dx" if engine == "unreal" and fmt != "glb" else "normal", was.get("normal"), non_color=True)
    if nrm:
        old = next((link.from_node for link in bsdf.inputs["Normal"].links if link.from_node.type == "NORMAL_MAP"), None)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.uv_map = old.uv_map if old else ""
        nt.links.new(nrm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    gltf_out = next((n for n in nt.nodes if n.type == "GROUP" and "Occlusion" in n.inputs), None)
    if gltf_out is None and (tex_map.get("orm") or tex_map.get("ao")):
        gltf_out = nt.nodes.new("ShaderNodeGroup")
        gltf_out.node_tree = _ensure_gltf_output_group()

    surface = was.get("roughness") or was.get("metallic")
    if tex_map.get("orm"):
        orm = show("orm", surface or was.get("occlusion"), non_color=True)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        if not tex_map.get("ao"):
            nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])
    elif tex_map.get("metallic_smoothness"):
        ms = show("metallic_smoothness", surface, non_color=True)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(ms.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
        nt.links.new(math("SUBTRACT", 1.0, ms.outputs["Alpha"]), bsdf.inputs["Roughness"])
    else:
        for slot, sock in (("roughness", "Roughness"), ("metallic", "Metallic")):
            if tex := show(slot, surface, non_color=True):
                nt.links.new(tex.outputs["Color"], bsdf.inputs[sock])
    # With `orm` only where the shade lies otherwise on the surface than the rest of it.
    if ao_t := show("ao", was.get("occlusion"), non_color=True):
        nt.links.new(ao_t.outputs["Color"], gltf_out.inputs["Occlusion"])

    # Extended channels -> glTF 2.0 extensions (KHR_materials_emissive_strength, transmission, volume)
    em = show("emission", was.get("emission"))
    if em:
        nt.links.new(em.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = float(look["glow"])
    passes = bsdf.inputs["Transmission Weight"]
    if tr := show("transmission", (_trace_socket_image(passes) or {}).get("node"), non_color=True):
        nt.links.new(tr.outputs["Color"], passes)
    thick = _trace_socket_image(gltf_out.inputs["Thickness"]) if gltf_out and "Thickness" in gltf_out.inputs else None
    if thick and tex_map.get("thickness"):  # is grey, so every part of it is the right one; metres stay beside it
        thick["node"].image = show("thickness", None, non_color=True).image

    _drop_unused_nodes(nt)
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
    usd_expected_occlusion_count: int = 0,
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
    notices_out = list(format_notices or [])
    if fmt == "usd":
        # Blender's USD importer drops UsdPreviewSurface.inputs:occlusion because Principled BSDF has no Occlusion input;
        # inspect the exported USD stage directly via OpenUSD to verify inputs:occlusion + its texture file survived.
        usd_occ_mats = _inspect_usd_file_occlusion_materials(file_path)
        if usd_occ_mats is None:
            if usd_expected_occlusion_count > 0:
                reasons.append("无法核验 USD occlusion 贴图绑定：当前 Blender 未提供 OpenUSD (pxr) Python 模块")
            else:
                notices_out.append("当前 Blender 未提供 OpenUSD (pxr) Python 模块，已跳过 USD occlusion 贴图核验")
        elif usd_occ_mats:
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
        "notices": notices_out,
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
        from assetstudio_topo_optimizer import optimize_quad_topology

        for o in objs:
            optimize_quad_topology(o, fair_iters=4, equalize_iters=3)

    _give_every_surface_a_material(objs)
    stats = _mesh_stats(objs)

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
    looks = list(spec["sets"])  # what the materials of the model look like, one for each texture set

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
            set_mats = [
                _make_engine_material(
                    f"{base_name}_{engine}_Set{si}_Mat" if len(looks) > 1 else f"{base_name}_{engine}_Mat",
                    look,
                    tex_sets[si]["files"] if tex_sets else tex_map,
                    engine,
                    fmt,
                )
                for si, look in enumerate(looks)
            ]
            orig_name_to_set = {str(mn): si for si, look in enumerate(looks) for mn in look["materials"]}

            set_material_names = [m.name for m in set_mats]  # the check of the file clears the scene

            # Decide which LOD ratios apply for this (engine, format)
            if fmt == "obj" or engine == "godot":
                eff_ratios = [1.0]
            else:
                eff_ratios = list(lod_ratios)

            lod_meshes: list[bpy.types.Object] = []
            for li, ratio in enumerate(eff_ratios):
                lm = _make_joined_lod(src_objs, f"{base_name}_LOD{li}", ratio)
                # Every texture set keeps its surfaces on the joined LOD meshes (never silently merge!)
                slot_to_set = [orig_name_to_set.get(m.name) if m else None for m in lm.data.materials]
                poly_sets = [slot_to_set[min(p.material_index, len(slot_to_set) - 1)] for p in lm.data.polygons]
                if None in poly_sets:
                    raise ValueError(f"{lm.name} has surfaces with a material that is in no texture set")
                lm.data.materials.clear()
                for sm in set_mats:
                    lm.data.materials.append(sm)
                lm.data.polygons.foreach_set("material_index", poly_sets)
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
                        export_extras=True,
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
                        colors_type=colors_of_points(engine),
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
                    _patch_usd_occlusion_maps(out_file, prep_info["usdOcclusionBindings"], notices=prep_info["notices"])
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
                usd_expected_occlusion_count=len(prep_info["usdOcclusionBindings"]) if fmt == "usd" else 0,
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
                    "materials": set_material_names,  # one for each texture set, in their order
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
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        sys.exit(1)
