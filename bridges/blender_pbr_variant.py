"""Headless Blender 5.2.2 PBR-Preserving Parametric Variant Generator.

Loads ANY high-resolution PBR `.glb` (any of the 16 built-in Poly Haven CC0 models
or any user-uploaded/generated model in `Store`) and applies non-destructive geometric,
surface-weathering, LOD, and PBR material adjustments while preserving 100% of the
original 1K/2K PBR textures (Albedo, Normal, Roughness, Metallic, AO, Alpha).

Supported parameters:
  - scale            (0.4 .. 2.5, default 1.0)    Overall uniform scale
  - heightScale      (0.5 .. 2.0, default 1.0)    Vertical (Z-up / glTF Y-up) scale multiplier
  - widthScale       (0.5 .. 2.0, default 1.0)    Horizontal (X/Y) width & depth multiplier
  - hueShift         (-0.5 .. 0.5, default 0.0)   Albedo HSV hue shift (cycles)
  - saturation       (0.0 .. 2.0, default 1.0)    Albedo HSV saturation multiplier
  - brightness       (0.3 .. 1.8, default 1.0)    Albedo HSV value/brightness multiplier
  - roughnessDelta   (-0.5 .. 0.5, default 0.0)   Additive roughness offset (clamped [0, 1])
  - metallicDelta    (-0.5 .. 0.5, default 0.0)   Additive metallic offset (clamped [0, 1])
  - normalStrength   (0.0 .. 2.5, default 1.0)    Normal map bump intensity
  - displaceStrength (0.0 .. 0.08, default 0.0)   Procedural 3D noise micro-displacement (meters)
  - targetTris       (0 or 3000..40000, default 0) Optional UV-preserving LOD target tri count

Usage:
  blender --background --factory-startup --python bridges/blender_pbr_variant.py -- <config.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _run_blender_variant(config_path: str) -> None:
    import bpy
    import numpy as np
    from mathutils import Vector

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    source_path = Path(cfg["sourcePath"])
    out_path = Path(cfg["outPath"])
    params: dict[str, Any] = cfg.get("params") or {}

    if not source_path.is_file():
        raise FileNotFoundError(f"Source GLB not found: {source_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scale = _clamp(params.get("scale", 1.0), 0.4, 2.5)
    height_scale = _clamp(params.get("heightScale", 1.0), 0.5, 2.0)
    width_scale = _clamp(params.get("widthScale", 1.0), 0.5, 2.0)
    hue_shift = _clamp(params.get("hueShift", 0.0), -0.5, 0.5)
    saturation = _clamp(params.get("saturation", 1.0), 0.0, 2.0)
    brightness = _clamp(params.get("brightness", 1.0), 0.3, 1.8)
    roughness_delta = _clamp(params.get("roughnessDelta", 0.0), -0.5, 0.5)
    metallic_delta = _clamp(params.get("metallicDelta", 0.0), -0.5, 0.5)
    normal_strength = _clamp(params.get("normalStrength", 1.0), 0.0, 2.5)
    displace_strength = _clamp(params.get("displaceStrength", 0.0), 0.0, 0.08)
    target_tris = int(params.get("targetTris", 0) or 0)
    if target_tris > 0:
        target_tris = max(3000, min(40000, target_tris))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source_path))

    # Detach visible meshes from empty wrappers preserving exact world transforms
    mesh_objs = [
        o for o in bpy.context.scene.objects
        if o.type == "MESH"
        and len(o.data.polygons) > 0
        and o.visible_get()
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
    ]
    for obj in mesh_objs:
        mw = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = mw

    keep_set = set(mesh_objs)
    for obj in list(bpy.context.scene.objects):
        if obj not in keep_set:
            bpy.data.objects.remove(obj, do_unlink=True)

    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not mesh_objs:
        raise RuntimeError(f"No mesh geometry found in {source_path}")

    for obj in mesh_objs:
        if obj.data.users > 1:
            obj.data = obj.data.copy()

    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    def _exact_bbox(objs: list[Any]) -> tuple[Vector, Vector]:
        min_x = min_y = min_z = float("inf")
        max_x = max_y = max_z = float("-inf")
        for o in objs:
            verts = o.data.vertices
            used = {vi for p in o.data.polygons for vi in p.vertices}
            for vi in used:
                c = verts[vi].co
                if c.x < min_x: min_x = c.x
                if c.y < min_y: min_y = c.y
                if c.z < min_z: min_z = c.z
                if c.x > max_x: max_x = c.x
                if c.y > max_y: max_y = c.y
                if c.z > max_z: max_z = c.z
        return Vector((min_x, min_y, min_z)), Vector((max_x, max_y, max_z))

    def _total_tris(objs: list[Any]) -> int:
        t = 0
        for o in objs:
            for p in o.data.polygons:
                n = len(p.vertices)
                if n >= 3:
                    t += n - 2
        return t

    # 1. Scale (around grounded horizontal center)
    mn, mx = _exact_bbox(mesh_objs)
    cx = 0.5 * (mn.x + mx.x)
    cy = 0.5 * (mn.y + mx.y)
    base_z = mn.z
    sx = scale * width_scale
    sy = scale * width_scale
    sz = scale * height_scale
    if abs(sx - 1.0) > 1e-5 or abs(sy - 1.0) > 1e-5 or abs(sz - 1.0) > 1e-5:
        for obj in mesh_objs:
            for v in obj.data.vertices:
                v.co.x = (v.co.x - cx) * sx
                v.co.y = (v.co.y - cy) * sy
                v.co.z = (v.co.z - base_z) * sz
            obj.data.update()

    # 2. Procedural 3D noise weathering micro-displacement
    if displace_strength > 1e-5:
        mn_d, mx_d = _exact_bbox(mesh_objs)
        max_dim = max(0.25, max(mx_d.x - mn_d.x, mx_d.y - mn_d.y, mx_d.z - mn_d.z))
        tex = bpy.data.textures.new(name="WeatheringNoise", type="CLOUDS")
        tex.noise_scale = max(0.08, max_dim * 0.14)
        tex.noise_depth = 3
        for obj in mesh_objs:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            mod = obj.modifiers.new(name="WeatheringDisplace", type="DISPLACE")
            mod.texture = tex
            mod.texture_coords = "OBJECT"
            mod.strength = displace_strength
            mod.mid_level = 0.5
            bpy.ops.object.modifier_apply(modifier=mod.name)

    # 3. Optional UV-preserving LOD decimation
    cur_tris = _total_tris(mesh_objs)
    if target_tris > 0 and cur_tris > target_tris:
        ratio = max(0.04, min(0.99, target_tris / float(cur_tris)))
        for obj in mesh_objs:
            if _total_tris([obj]) < 200:
                continue
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            mod = obj.modifiers.new(name="ParametricLOD", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = ratio
            mod.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=mod.name)

    # 4. Re-seat exact ground contact (center X/Y at 0, exact minZ = 0.0)
    mn_f, mx_f = _exact_bbox(mesh_objs)
    shift = Vector((-0.5 * (mn_f.x + mx_f.x), -0.5 * (mn_f.y + mx_f.y), -mn_f.z))
    for obj in mesh_objs:
        for v in obj.data.vertices:
            v.co += shift
        obj.data.update()

    # 5. PBR-Preserving Material Adjustments
    # Note on glTF 2.0 fidelity:
    #   Blender's glTF 2.0 exporter maps direct ImageTexture -> Principled BSDF sockets
    #   and NormalMap.Strength cleanly, whereas intermediate ShaderNodeHueSaturation or
    #   ShaderNodeMath nodes on textured sockets are ignored/dropped by glTF export.
    #   Therefore:
    #     - For textured channels, we apply exact vectorized HSV / additive Roughness /
    #       Metallic transforms directly on cloned RGBA pixel buffers of the 1K/2K PBR
    #       textures (preserving alpha channels and full texture detail) while keeping
    #       clean Principled BSDF wiring so the exported GLB renders identically in Three.js.
    #     - For untextured sockets, we wire/update Principled BSDF via HueSaturation / Math
    #       and evaluate final clamped factors directly onto Principled BSDF inputs.
    color_changed = (
        abs(hue_shift) > 1e-4
        or abs(saturation - 1.0) > 1e-4
        or abs(brightness - 1.0) > 1e-4
    )
    rough_changed = abs(roughness_delta) > 1e-4
    metal_changed = abs(metallic_delta) > 1e-4
    normal_changed = abs(normal_strength - 1.0) > 1e-4

    def _transform_hsv_rgb_array(rgb: Any, h_shift: float, s_mult: float, v_mult: float) -> Any:
        """Vectorized RGB [0..1] -> HSV -> (H+shift, S*mult, V*mult) -> RGB [0..1]."""
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin

        h = np.zeros_like(cmax)
        mask = delta > 1e-6
        rm = mask & (cmax == r)
        gm = mask & (cmax == g) & (~rm)
        bm = mask & (~rm) & (~gm)
        h[rm] = (((g[rm] - b[rm]) / delta[rm]) % 6.0) / 6.0
        h[gm] = (((b[gm] - r[gm]) / delta[gm]) + 2.0) / 6.0
        h[bm] = (((r[bm] - g[bm]) / delta[bm]) + 4.0) / 6.0

        s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
        v = cmax

        h = (h + h_shift) % 1.0
        s = np.clip(s * s_mult, 0.0, 1.0)
        v = np.clip(v * v_mult, 0.0, 1.0)

        h6 = h * 6.0
        sector = np.floor(h6).astype(np.int32) % 6
        f = h6 - np.floor(h6)
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)

        out = np.empty_like(rgb)
        for sec, (rr, gg, bb) in enumerate((
            (v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q),
        )):
            m = sector == sec
            out[m, 0] = rr[m]
            out[m, 1] = gg[m]
            out[m, 2] = bb[m]
        return np.clip(out, 0.0, 1.0)

    def _transform_single_rgb(rgb_tuple: tuple[float, float, float]) -> tuple[float, float, float]:
        arr = np.array([[rgb_tuple]], dtype=np.float32)
        res = _transform_hsv_rgb_array(arr, hue_shift, saturation, brightness)[0, 0]
        return (float(res[0]), float(res[1]), float(res[2]))

    def _find_upstream_image_node(socket: Any) -> tuple[Any, str | None]:
        """Trace upstream from a Principled BSDF socket to find (TEX_IMAGE node, channel_name)."""
        visited = set()
        queue = [(socket, None)]
        while queue:
            sock, ch = queue.pop(0)
            if not sock.is_linked:
                continue
            for link in sock.links:
                node = link.from_node
                from_sock = link.from_socket
                if node.name in visited:
                    continue
                visited.add(node.name)
                if node.type == "TEX_IMAGE" and node.image is not None:
                    return node, ch
                next_ch = ch
                if node.type in ("SEPARATE_COLOR", "SEPRGB"):
                    sname = from_sock.name.lower()
                    if sname.startswith("r"):
                        next_ch = "R"
                    elif sname.startswith("g"):
                        next_ch = "G"
                    elif sname.startswith("b"):
                        next_ch = "B"
                for inp in node.inputs:
                    if inp.is_linked:
                        queue.append((inp, next_ch))
        return None, None

    processed_albedo_imgs: dict[str, Any] = {}
    processed_arm_imgs: dict[str, Any] = {}

    def _edit_image_pixels(img: Any, fn: Any, cache: dict[str, Any], suffix: str) -> Any:
        key = f"{img.name}__{suffix}"
        if key in cache:
            return cache[key]
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            return img
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        rgba = buf.reshape((h, w, 4))
        fn(rgba)
        img.pixels.foreach_set(rgba.ravel())
        try:
            img.pack()
        except Exception:
            pass
        cache[key] = img
        return img

    def _apply_albedo_grade(rgba: Any) -> None:
        # Blender stores image pixels in linear or sRGB depending on colorspace;
        # HSV grading on RGB channels directly preserves alpha (rgba[..., 3]) untouched.
        rgba[..., :3] = _transform_hsv_rgb_array(rgba[..., :3], hue_shift, saturation, brightness)

    # Track per-image channel deltas for packed ARM / MetallicRoughness maps so each image
    # is modified exactly once with both roughnessDelta and metallicDelta combined.
    arm_channel_edits: dict[Any, dict[str, float]] = {}

    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue

        # 5a. Base Color: Hue / Saturation / Brightness
        if color_changed:
            bc_sock = bsdf.inputs.get("Base Color")
            if bc_sock is not None:
                if bc_sock.is_linked:
                    tex_node, _ = _find_upstream_image_node(bc_sock)
                    if tex_node is not None and tex_node.image is not None:
                        _edit_image_pixels(tex_node.image, _apply_albedo_grade, processed_albedo_imgs, "hsv")
                    else:
                        # Inject ShaderNodeHueSaturation upstream for procedural/non-image color chains
                        orig_link = bc_sock.links[0]
                        src_sock = orig_link.from_socket
                        nt.links.remove(orig_link)
                        hsv_node = nt.nodes.new("ShaderNodeHueSaturation")
                        hsv_node.inputs["Hue"].default_value = _clamp(0.5 + hue_shift, 0.0, 1.0)
                        hsv_node.inputs["Saturation"].default_value = saturation
                        hsv_node.inputs["Value"].default_value = brightness
                        nt.links.new(src_sock, hsv_node.inputs["Color"])
                        nt.links.new(hsv_node.outputs["Color"], bc_sock)
                else:
                    r, g, b, a = bc_sock.default_value
                    nr, ng, nb = _transform_single_rgb((r, g, b))
                    bc_sock.default_value = (nr, ng, nb, a)

        # 5b. Roughness Delta
        if rough_changed:
            r_sock = bsdf.inputs.get("Roughness")
            if r_sock is not None:
                if r_sock.is_linked:
                    tex_node, ch = _find_upstream_image_node(r_sock)
                    if tex_node is not None and tex_node.image is not None:
                        arm_channel_edits.setdefault(tex_node.image, {})[ch or "G"] = roughness_delta
                    else:
                        orig_link = r_sock.links[0]
                        src_sock = orig_link.from_socket
                        nt.links.remove(orig_link)
                        math_node = nt.nodes.new("ShaderNodeMath")
                        math_node.operation = "ADD"
                        math_node.use_clamp = True
                        math_node.inputs[1].default_value = roughness_delta
                        nt.links.new(src_sock, math_node.inputs[0])
                        nt.links.new(math_node.outputs["Value"], r_sock)
                else:
                    r_sock.default_value = _clamp(r_sock.default_value + roughness_delta, 0.0, 1.0)

        # 5c. Metallic Delta
        if metal_changed:
            m_sock = bsdf.inputs.get("Metallic")
            if m_sock is not None:
                if m_sock.is_linked:
                    tex_node, ch = _find_upstream_image_node(m_sock)
                    if tex_node is not None and tex_node.image is not None:
                        arm_channel_edits.setdefault(tex_node.image, {})[ch or "B"] = metallic_delta
                    else:
                        orig_link = m_sock.links[0]
                        src_sock = orig_link.from_socket
                        nt.links.remove(orig_link)
                        math_node = nt.nodes.new("ShaderNodeMath")
                        math_node.operation = "ADD"
                        math_node.use_clamp = True
                        math_node.inputs[1].default_value = metallic_delta
                        nt.links.new(src_sock, math_node.inputs[0])
                        nt.links.new(math_node.outputs["Value"], m_sock)
                else:
                    m_sock.default_value = _clamp(m_sock.default_value + metallic_delta, 0.0, 1.0)

        # 5d. Normal Map Strength (natively exported to glTF normalTexture.scale!)
        if normal_changed:
            for node in nt.nodes:
                if node.type == "NORMAL_MAP":
                    strength_inp = node.inputs.get("Strength")
                    if strength_inp is not None:
                        strength_inp.default_value = normal_strength

    # Apply accumulated ARM / Roughness / Metallic image channel offsets cleanly once per image
    ch_to_idx = {"R": 0, "G": 1, "B": 2}
    for img, deltas in arm_channel_edits.items():
        def _apply_arm(rgba: Any, _deltas: dict[str, float] = deltas) -> None:
            for ch_name, delta_val in _deltas.items():
                idx = ch_to_idx.get(ch_name)
                if idx is not None:
                    rgba[..., idx] = np.clip(rgba[..., idx] + delta_val, 0.0, 1.0)

        _edit_image_pixels(img, _apply_arm, processed_arm_imgs, "arm")

    # Pack all modified textures and export self-contained GLB
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_image_format="AUTO",
        export_jpeg_quality=88,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_yup=True,
        export_apply=True,
    )

    mn_out, mx_out = _exact_bbox(mesh_objs)
    dims_out = mx_out - mn_out
    result = {
        "outPath": str(out_path),
        "sizeBytes": out_path.stat().st_size,
        "vertexCount": sum(len(o.data.vertices) for o in mesh_objs),
        "triangleCount": _total_tris(mesh_objs),
        "materialCount": len(bpy.data.materials),
        "imageCount": len(bpy.data.images),
        "dimensions": [round(dims_out.x, 3), round(dims_out.y, 3), round(dims_out.z, 3)],
        "minZ": round(mn_out.z, 6),
    }
    print("VARIANT_RESULT_JSON:" + json.dumps(result, ensure_ascii=False), flush=True)


def main() -> None:
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1 :]
    else:
        args = sys.argv[1:]
    if not args:
        raise SystemExit("Usage: blender -b --python blender_pbr_variant.py -- <config.json>")
    _run_blender_variant(args[0])


if __name__ == "__main__":
    main()
