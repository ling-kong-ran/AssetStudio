"""Stage 6 (Check Under Light): dual-light Cycles verification renders (neutral studio + warm low sun),
per-part CIE Delta E measurement against assigned palette, and untextured-part detection.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import studio_materials  # noqa: E402


def _argv() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def _scene_bounds(objs):
    pts = []
    for ob in objs:
        me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        w = np.asarray(ob.matrix_world, np.float32)
        pts.append(co.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3])
    stack = np.vstack(pts)
    bmin = stack.min(axis=0)
    bmax = stack.max(axis=0)
    center = 0.5 * (bmin + bmax)
    dims = bmax - bmin
    size = float(np.linalg.norm(dims))
    longest = float(dims.max())
    return center, dims, max(size, 1e-4), max(longest, 1e-4)


def _clear_lights_and_cameras():
    for ob in list(bpy.data.objects):
        if ob.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(ob, do_unlink=True)


def _setup_lighting(mode: str, center: np.ndarray, longest: float, *, studio_key=None):
    """Configure either calibrated 'neutral' studio environment or 'warm_sun' low golden-hour sun."""
    _clear_lights_and_cameras()
    scene = bpy.context.scene
    world = bpy.data.worlds.new(f"_LightCheck_{mode}")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.world = world

    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    r = max(float(longest), 0.5)

    def _add_area(name, loc, energy, size, color):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy * (r * r)
        ld.size = size * r
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = (cx + loc[0] * r, cy + loc[1] * r, cz + loc[2] * r)
        direction = Vector((cx, cy, cz)) - lo.location
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)
        return lo

    def _add_sun(name, direction_from, energy, angle_deg, color):
        ld = bpy.data.lights.new(name, type="SUN")
        ld.energy = energy
        ld.angle = math.radians(angle_deg)
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = (cx, cy, cz + 2.0 * r)
        dvec = Vector((-direction_from[0], -direction_from[1], -direction_from[2])).normalized()
        lo.rotation_euler = dvec.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)
        return lo

    if mode == "neutral_cal":
        # Calibrated neutral D65 diffuse studio dome for accurate palette CIE Delta E measurement:
        # even omnidirectional soft white lighting (no hotspot specular blowouts) + transparent film
        # so background pixels never bleed into thin parts.
        bg.inputs["Color"].default_value = (0.96, 0.96, 0.96, 1.0)
        bg.inputs["Strength"].default_value = 0.95
        _add_area("Key", (-1.8, -2.2, 2.2), 6.0, 3.6, (1.0, 1.0, 1.0))
        _add_area("Fill", (2.2, -1.6, 1.4), 5.0, 3.6, (1.0, 1.0, 1.0))
        _add_area("Back", (0.2, 2.5, 1.8), 5.0, 3.6, (1.0, 1.0, 1.0))
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
    elif mode == "neutral":
        # Clean neutral studio environment with crisp sculptural key/fill/rim + subtle studio sky gradient
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.14, 0.15, 0.17, 1.0)
        ramp.color_ramp.elements[1].position = 0.72
        ramp.color_ramp.elements[1].color = (0.58, 0.60, 0.64, 1.0)
        nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.85

        if studio_key:
            # Only the optional second preview uses the estimate. GLB is
            # Y-up, while area lights here are placed in Blender coordinates.
            x, y, z = studio_key["directionYUp"]
            # Regularise the direction with the standard rig. A single
            # perspective often constrains azimuth better than elevation.
            standard = Vector((-1.8, -2.1, 2.3)).normalized()
            key = standard.lerp(Vector((x, -z, y)).normalized(), 0.6).normalized()
            across = Vector((z, x, 0)).normalized()
            up = Vector((0, 0, 1))
            intensity = float(np.clip(studio_key["contrast"], 0.15, 0.65))
            _add_area("StudioKey", key * 2.85, 56 + 17 * intensity, 1.35, (1.0, 0.88, 0.78))
            _add_area("StudioFill", across * 2.4 + up * 1.5, 19 - 12 * intensity, 3.1, (0.67, 0.79, 1.0))
            _add_area("StudioRim", (-key + up * 1.5).normalized() * 2.8, 31, 1.4, (0.87, 0.95, 1.0))
            _add_area("Sky", (0, 0, 3.2), 13, 3.8, (1.0, 0.99, 0.98))
        else:
            _add_area("StudioKey", (-1.8, -2.1, 2.3), 52.0, 1.8, (1.0, 0.99, 0.98))
            _add_area("StudioFill", (2.3, -1.5, 1.2), 20.0, 2.6, (0.93, 0.96, 1.0))
            _add_area("StudioRim", (0.6, 2.4, 1.9), 30.0, 1.6, (0.96, 0.98, 1.0))
        _add_area("StudioUnder", (0.0, -1.2, -1.9), 8.0, 2.8, (0.85, 0.88, 0.94))
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast" if studio_key else "None"
        scene.view_settings.exposure = 0.06 if studio_key else 0.15
    elif mode == "warm_sun":
        # Warm low sun (golden hour ~22 deg elevation) + cool sky dome fill
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.14, 0.13, 0.15, 1.0)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (0.34, 0.48, 0.74, 1.0)
        nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.72

        _add_sun("WarmLowSun", (-0.82, -0.58, 0.40), 4.6, 2.8, (1.0, 0.80, 0.56))
        _add_area("CoolSkyFill", (2.2, 1.6, 2.0), 22.0, 3.0, (0.68, 0.84, 1.0))
        _add_area("BounceWarm", (-1.0, -2.0, -1.2), 7.0, 2.5, (1.0, 0.82, 0.64))
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.10


def _make_camera(name: str, center: np.ndarray, direction: tuple[float, float, float], size: float, *, ortho: bool, lens: float = 55.0):
    cd = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(cam)
    d = Vector(direction).normalized()
    c = Vector((float(center[0]), float(center[1]), float(center[2])))
    if ortho:
        cd.type = "ORTHO"
        cd.ortho_scale = size * 0.92
        cam.location = c + d * (size * 2.5)
    else:
        cd.type = "PERSP"
        cd.lens = lens
        cam.location = c + d * (size * 2.15)
    cd.clip_start = max(size * 0.01, 0.005)
    cd.clip_end = size * 40.0
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    return cam


def _fit_concept_camera(cam, direction, size, projection):
    if not projection:
        cam.data.ortho_scale = size * 1.04
        return
    distance = float(projection["distance"])
    cam.location = Vector(projection["target"]) + Vector(direction).normalized() * distance
    cam.data.type = "PERSP"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.
    cam.data.lens = 36. * float(projection["focal"])
    cam.data.shift_x = float(projection["shiftX"])
    cam.data.shift_y = float(projection["shiftY"])
    cam.data.clip_end = max(cam.data.clip_end, distance + 2 * size)


_renderer = "CPU"


def _select_renderer(requested: str) -> str:
    """Only configure this factory-startup subprocess. Never edit saved preferences."""
    if requested == "cpu":
        return "CPU"
    for backend in (("OPTIX", "CUDA") if requested == "auto" else (requested.upper(),)):
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = backend
            devices = prefs.get_devices_for_type(backend)
            if not any(d.type == backend for d in devices):
                continue
            for device in devices:
                device.use = device.type == backend
            return backend
        except (KeyError, AttributeError, TypeError, ValueError, RuntimeError):
            continue
    return "CPU"


def _render_to_array(cam, res: int, samples: int, *, transparent: bool = False, denoise: bool = True, out_png: Path | None = None) -> np.ndarray:
    global _renderer
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.engine = "CYCLES"
    # Reuse acceleration structures and compiled kernels between cameras
    # within this single background scene. Blender tracks shader changes.
    scene.render.use_persistent_data = True
    scene.cycles.device = "CPU" if _renderer == "CPU" else "GPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = bool(denoise)
    scene.cycles.max_bounces = 6
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 6
    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = bool(transparent)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.image_settings.color_depth = "8"

    import tempfile
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        target = out_png
        cleanup = False
    else:
        tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tf.close()
        target = Path(tf.name)
        cleanup = True

    scene.render.filepath = str(target)
    try:
        result = bpy.ops.render.render(write_still=True)
    except RuntimeError:
        if _renderer == "CPU":
            raise
        _renderer = "CPU"
        scene.cycles.device = "CPU"
        result = bpy.ops.render.render(write_still=True)
    if "FINISHED" not in result:
        raise RuntimeError("Cycles render did not finish")

    # Read rendered PNG back via Blender image loader (no PIL dependency inside Blender)
    im = bpy.data.images.load(str(target), check_existing=False)
    try:
        # Downstream code expects encoded PNG values (sRGB for colour, raw bytes for IDs).
        # Blender normally turns those bytes into scene-linear values on image.pixels.
        im.colorspace_settings.name = "Non-Color"
        w, h = int(im.size[0]), int(im.size[1])
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        arr = px.reshape(h, w, 4)[::-1, :, :].copy()  # top-down float32 [0, 1]
    finally:
        bpy.data.images.remove(im)
        if cleanup:
            try:
                target.unlink()
            except OSError:
                pass
    return arr


def _render_part_id_map(objs, cam, res: int, *, domains: dict[str, float] | None = None) -> np.ndarray:
    """Render crisp unlit integer part IDs (1..N; 0 = background) matching `cam`."""
    scene = bpy.context.scene
    saved_mats = []
    temp_mats = []
    prev_world = scene.world
    prev_vt = scene.view_settings.view_transform
    prev_exp = scene.view_settings.exposure
    prev_filter = scene.cycles.pixel_filter_type
    prev_fwidth = scene.cycles.filter_width
    prev_dither = scene.render.dither_intensity
    try:
        w = bpy.data.worlds.new("_PartIDWorld")
        w.use_nodes = True
        bg = w.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs["Strength"].default_value = 0.0
        scene.world = w
        scene.view_settings.view_transform = "Raw"
        scene.view_settings.exposure = 0.0
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 0.01
        scene.render.dither_intensity = 0.0

        def id_material(idx):
            m = bpy.data.materials.new(f"_ID_{idx}")
            m.use_nodes = True
            nt = m.node_tree
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            em = nt.nodes.new("ShaderNodeEmission")
            # A raw 8-bit PNG has three bytes for a surface index. Zero means background.
            if idx.bit_length() > 24:
                raise ValueError("The RGB8 surface ID map cannot encode more than 16777215 non-background IDs.")
            r = (idx & 0xFF) / 255.0
            g = ((idx >> 8) & 0xFF) / 255.0
            b = (idx >> 16) / 255.0
            em.inputs["Color"].default_value = (r, g, b, 1.0)
            em.inputs["Strength"].default_value = 1.0
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            temp_mats.append(m)
            return m

        for idx, ob in enumerate(objs, start=1):
            # Clearing a mesh's material list also resets face slot indices. Override per object instead.
            if not ob.material_slots:
                ob.data.materials.append(None)
            for slot in ob.material_slots:
                saved_mats.append((slot, slot.link, slot.material))
                value = idx
                if domains is not None:
                    name = ob.name
                    if len(ob.material_slots) > 1:
                        if slot.material is None:
                            raise ValueError(f"Empty material slot on {name!r}. Assign it before calibration.")
                        name += ":" + studio_materials.source_slot(slot.material)
                    if name in domains:
                        raise ValueError(f"Ambiguous surface ID {name!r}. Check source slot IDs before calibration.")
                    domains[name] = _emissive_strength([slot.material])
                    value = len(domains)
                slot.link = "OBJECT"
                slot.material = id_material(value)

        arr = _render_to_array(cam, res, samples=1, transparent=False, denoise=False)
        u8 = np.clip(np.rint(arr[:, :, :3] * 255.0), 0, 255).astype(np.int32)
        ids = u8[:, :, 0] + (u8[:, :, 1] << 8) + (u8[:, :, 2] << 16)
        return ids
    finally:
        for slot, link, mat in saved_mats:
            slot.material = mat
            slot.link = link
        for m in temp_mats:
            if m.name in bpy.data.materials:
                bpy.data.materials.remove(m)
        if scene.world and scene.world.name == "_PartIDWorld":
            old_w = scene.world
            scene.world = prev_world
            bpy.data.worlds.remove(old_w)
        else:
            scene.world = prev_world
        scene.view_settings.view_transform = prev_vt
        scene.view_settings.exposure = prev_exp
        scene.cycles.pixel_filter_type = prev_filter
        scene.cycles.filter_width = prev_fwidth
        scene.render.dither_intensity = prev_dither


def _object_emissive_strength(ob) -> float:
    """Return max Principled BSDF Emission Strength across an object's materials (0.0 if non-emissive)."""
    return _emissive_strength(ob.data.materials)


def _emissive_strength(materials) -> float:
    best = 0.0
    for mat in materials:
        if not mat or not mat.use_nodes or not mat.node_tree:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        if "Emission Strength" in bsdf.inputs:
            st = float(bsdf.inputs["Emission Strength"].default_value)
            if st > best:
                ec = bsdf.inputs.get("Emission Color")
                if ec is not None and (ec.is_linked or max(ec.default_value[:3]) > 1e-4):
                    best = st
    return best


def _render_unlit_channel_map(objs, cam, res: int, channel: str = "base") -> np.ndarray:
    """Render unclipped sRGB unlit `base` (Base Color) or `emission` (Emission Color at strength=1.0)."""
    scene = bpy.context.scene
    saved_mats = []
    temp_mats = []
    prev_world = scene.world
    prev_vt = scene.view_settings.view_transform
    prev_look = scene.view_settings.look
    prev_exp = scene.view_settings.exposure
    try:
        w = bpy.data.worlds.new("_UnlitChannelWorld")
        w.use_nodes = True
        bg = w.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs["Strength"].default_value = 0.0
        scene.world = w
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0

        for oi, ob in enumerate(objs):
            new_mats = []
            for mi, mat in enumerate(ob.data.materials):
                # Keep UV selectors, vertex colour, tints and image samplers
                # connected when measuring the unlit channel.
                tm = mat.copy() if mat and mat.node_tree else bpy.data.materials.new(f"_Unlit_{channel}_{oi}_{mi}")
                if tm.node_tree is None:
                    tm.use_nodes = True
                nt = tm.node_tree
                for old in list(nt.nodes):
                    if old.type=="OUTPUT_MATERIAL":
                        nt.nodes.remove(old)
                out = nt.nodes.new("ShaderNodeOutputMaterial")
                em = nt.nodes.new("ShaderNodeEmission")
                em.inputs["Strength"].default_value = 1.0
                em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

                bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat else None
                if bsdf is not None:
                    if channel == "base":
                        inp = bsdf.inputs.get("Base Color")
                    else:
                        st = float(bsdf.inputs["Emission Strength"].default_value) if "Emission Strength" in bsdf.inputs else 0.0
                        inp = bsdf.inputs.get("Emission Color") if st > 1e-4 else None
                    if inp is not None:
                        if inp.is_linked:
                            nt.links.new(inp.links[0].from_socket, em.inputs["Color"])
                        else:
                            c = inp.default_value
                            em.inputs["Color"].default_value = (float(c[0]), float(c[1]), float(c[2]), 1.0)
                temp_mats.append(tm)
                new_mats.append(tm)
            for slot, tm in zip(ob.material_slots, new_mats):
                saved_mats.append((slot, slot.link, slot.material))
                slot.link = "OBJECT"
                slot.material = tm

        arr = _render_to_array(cam, res, samples=1, transparent=True, denoise=False)
        return arr
    finally:
        for slot, link, mat in saved_mats:
            slot.material = mat
            slot.link = link
        for m in temp_mats:
            if m.name in bpy.data.materials:
                bpy.data.materials.remove(m)
        if scene.world and scene.world.name == "_UnlitChannelWorld":
            old_w = scene.world
            scene.world = prev_world
            bpy.data.worlds.remove(old_w)
        else:
            scene.world = prev_world
        scene.view_settings.view_transform = prev_vt
        scene.view_settings.look = prev_look
        scene.view_settings.exposure = prev_exp


def _linked_color_image(socket):
    """Walk only the active colour branch. A normal map alone is not albedo."""
    todo=[socket]
    seen=set()
    while todo:
        port=todo.pop()
        for link in port.links:
            node=link.from_node
            if node in seen:
                continue
            seen.add(node)
            if node.type=="TEX_IMAGE":
                if node.image is not None and node.image.size[0]>0 and node.image.size[1]>0:
                    return True
                continue
            todo.extend(i for i in node.inputs if i.is_linked and i.enabled and i.type in {"RGBA","VALUE"})
    return False


def _check_untextured_parts(objs) -> list[str]:
    """Return names of any mesh part whose material lacks a linked Base Color texture image."""
    untextured = []
    for ob in objs:
        has_tex = False
        for mat in ob.data.materials:
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and bsdf.inputs["Base Color"].is_linked:
                if _linked_color_image(bsdf.inputs["Base Color"]):
                    has_tex = True
                    break
        if not has_tex:
            untextured.append(ob.name)
    return untextured


def _measure_part_palette_delta_e(
    objs,
    cal_renders: list[np.ndarray],
    id_maps: list[np.ndarray],
    material_plan: dict,
) -> tuple[dict[str, dict], list[str]]:
    """Measure per-part rendered sRGB median (lit interior) under calibrated neutral light vs assigned palette."""
    results: dict[str, dict] = {}
    failures: list[str] = []

    for idx, ob in enumerate(objs, start=1):
        pname = ob.name
        # Find matching plan entry (direct part name or primary material slot for multi-material part)
        plan_entry = material_plan.get(pname)
        slot_entries = []
        if plan_entry is None:
            for k, v in material_plan.items():
                if k == pname or k.startswith(f"{pname}:"):
                    slot_entries.append(v)
            if slot_entries:
                plan_entry = slot_entries[0]
        if plan_entry is None:
            continue

        # Extract authored colours & layer types from the explicit authored stack
        layers = list(plan_entry.get("layers") or [])
        palette_hex = list(plan_entry.get("authoredColors") or [])
        if not palette_hex:
            for lyr in layers:
                if lyr.get("color"):
                    palette_hex.append(str(lyr["color"]))
                if lyr.get("secondary_color") and lyr.get("type") in ("stripes", "masonry"):
                    palette_hex.append(str(lyr["secondary_color"]))
        if not palette_hex:
            continue
        ltypes = {str(lyr.get("type", "")).lower() for lyr in layers}
        is_transmissive_or_emissive = bool(ltypes & {"transmission", "emission"})

        # Gather all rendered pixels for this part across the calibrated views
        pix_list = []
        for rgb_a, id_m in zip(cal_renders, id_maps):
            m = (id_m == idx) & (rgb_a[:, :, 3] > 0.95)
            if int(m.sum()) < 8:
                continue
            p = np.pad(m, 1, mode="constant", constant_values=False)
            er = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            sel = er if int(er.sum()) >= 12 else m
            pix_list.append(rgb_a[sel, :3])

        if not pix_list:
            results[pname] = {
                "layerTypes": [str(l.get("type", "")) for l in layers],
                "authoredColors": palette_hex[:3],
                "renderedHex": None,
                "deltaE": None,
                "pixels": 0,
                "skipped": "not_visible",
            }
            continue

        all_px = np.concatenate(pix_list, axis=0)
        lin_px = studio_materials.srgb_to_linear(all_px)
        lum = lin_px[:, 0] * 0.2126 + lin_px[:, 1] * 0.7152 + lin_px[:, 2] * 0.0722

        if len(lum) >= 20:
            lo = float(np.percentile(lum, 40.0))
            hi = float(np.percentile(lum, 70.0))
            lit = (lum >= lo) & (lum <= max(hi, lo + 1e-4))
            sel_srgb = all_px[lit] if lit.any() else all_px
        else:
            sel_srgb = all_px

        med_srgb = np.median(sel_srgb, axis=0)
        rendered_hex = studio_materials.srgb_to_hex(med_srgb)

        cand_palettes = [palette_hex[0]]
        if len(slot_entries) > 1:
            cand_palettes = [
                e["layers"][0]["color"] for e in slot_entries
                if e.get("layers") and e["layers"][0].get("color")
            ] or cand_palettes
        elif ("stripes" in ltypes or "masonry" in ltypes) and len(palette_hex) >= 2:
            c0 = studio_materials.hex_to_srgb(palette_hex[0])
            c1 = studio_materials.hex_to_srgb(palette_hex[1])
            cand_palettes = [palette_hex[0], palette_hex[1], studio_materials.srgb_to_hex(0.5 * (c0 + c1))]

        best_de = min(studio_materials.cie_delta_e(med_srgb, studio_materials.hex_to_srgb(h)) for h in cand_palettes)

        pal_lum = float(studio_materials.srgb_to_linear(studio_materials.hex_to_srgb(palette_hex[0])).mean())
        rend_lum = float(studio_materials.srgb_to_linear(med_srgb).mean())
        near_black = (pal_lum > 0.12) and (rend_lum < 0.025)

        results[pname] = {
            "layerTypes": [str(l.get("type", "")) for l in layers],
            "authoredColors": palette_hex[:3],
            "renderedHex": rendered_hex,
            "deltaE": round(best_de, 2),
            "pixels": int(len(all_px)),
            "opaqueCheck": not is_transmissive_or_emissive,
            "passed": (not near_black) and (is_transmissive_or_emissive or best_de < 10.0),
        }
        if near_black:
            failures.append(f"Part '{pname}' rendered near-black ({rendered_hex}) vs authored {palette_hex[0]}")
        elif (not is_transmissive_or_emissive) and best_de >= 10.0:
            failures.append(f"Part '{pname}' neutral-light CIE deltaE={best_de:.2f} >= 10.0 ({rendered_hex} vs {palette_hex[0]})")

    return results, failures


def main() -> None:
    global _renderer
    args = _argv()
    if len(args) < 3:
        raise SystemExit(
            "Usage: blender_light_check.py -- <in_glb> <out_dir> <options_json>"
        )
    in_glb = Path(args[0]).resolve()
    out_dir = Path(args[1]).resolve()
    opts = json.loads(args[2]) if len(args) >= 3 else {}
    out_dir.mkdir(parents=True, exist_ok=True)

    mode = str(opts.get("mode", "quick"))
    valid_modes = ("quick", "eight", "concept_preview", "concept_domains", "concept_check")
    if mode not in valid_modes:
        raise ValueError(f"Unknown light check mode {mode!r} (expected one of {', '.join(valid_modes)})")
    res = int(opts.get("res", 512))
    samples = int(opts.get("samples", 24))
    cal_res = int(opts.get("calRes", 320))
    material_plan = dict(opts.get("materialPlan") or {})
    concept_cam_dir = opts.get("conceptCameraDir")  # optional [x, y, z] for hero concept-angle shot

    t0 = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _renderer = _select_renderer(opts.get("renderDevice", "cpu"))
    bpy.ops.import_scene.gltf(filepath=str(in_glb))
    bpy.context.view_layer.update()

    objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not objs:
        raise RuntimeError(f"No mesh objects imported from {in_glb}")

    untextured = _check_untextured_parts(objs)
    center, dims, size, longest = _scene_bounds(objs)

    if mode == "concept_preview":
        _setup_lighting("neutral_cal", center, longest)
        cam = _make_camera("concept_preview", center, tuple(concept_cam_dir), size, ortho=True)
        _fit_concept_camera(cam, concept_cam_dir, size, opts.get("conceptProjection"))
        _render_to_array(cam, res, samples=samples, transparent=True, denoise=True,
                         out_png=out_dir / "concept_lit.png")
        if opts.get("studioPreview"):
            # The first, calibrated render is the comparison baseline. Recreate
            # the exact same camera since changing lights removes old cameras.
            _setup_lighting("neutral", center, longest, studio_key=opts.get("studioKey"))
            cam = _make_camera("studio_preview", center, tuple(concept_cam_dir), size, ortho=True)
            _fit_concept_camera(cam, concept_cam_dir, size, opts.get("conceptProjection"))
            _render_to_array(cam, res, samples=samples, transparent=True, denoise=True,
                             out_png=out_dir / "studio_lit.png")
        return

    if mode == "concept_domains":
        # One orthographic frame for every material. Occluded faces have no ID pixels.
        _setup_lighting("neutral_cal", center, longest)
        cam = _make_camera("concept_domains", center, tuple(concept_cam_dir), size, ortho=True)
        rgb = _render_to_array(cam, cal_res, samples=12, transparent=True, denoise=False,
                               out_png=out_dir / "lit.png")
        domains: dict[str, float] = {}
        ids = _render_part_id_map(objs, cam, cal_res, domains=domains)
        frames = {"rgb": rgb, "ids": ids}
        if any(_object_emissive_strength(o) > 1e-4 for o in objs):
            for channel in ("base", "emission"):
                frames[channel] = _render_unlit_channel_map(objs, cam, cal_res, channel=channel)
        np.savez(out_dir / "domains.npz", **frames)
        (out_dir / "light_check.json").write_text(json.dumps({
            "domains": list(domains), "untexturedParts": untextured, "strength": domains,
        }), encoding="utf-8")
        return

    if mode == "eight":
        cam_specs = [
            ("front",  (0.0, -1.0, 0.0),  True),
            ("right",  (1.0,  0.0, 0.0),  True),
            ("back",   (0.0,  1.0, 0.0),  True),
            ("left",   (-1.0, 0.0, 0.0),  True),
            ("tq_fl",  (-1.0, -1.0, 0.68), False),
            ("tq_fr",  (1.0,  -1.0, 0.68), False),
            ("tq_br",  (1.0,   1.0, 0.68), False),
            ("tq_bl",  (-1.0,  1.0, 0.68), False),
        ]
        if concept_cam_dir:
            cam_specs.append(("concept_angle", tuple(float(v) for v in concept_cam_dir), True))
    else:
        cam_specs = [
            ("tq_fl", (-1.0, -1.0, 0.62), False),
            ("tq_br", (1.0,   1.0, 0.62), False),
        ]

    # 1. Calibrated neutral renders + Part-ID maps (for exact CIE Delta E & per-part concept checks)
    cal_cam_specs = [
        ("cal_fl", (-1.0, -1.0, 0.55), False),
        ("cal_br", (1.0,   1.0, 0.55), False),
        ("cal_top", (0.05, -0.25, 1.0), True),
    ]
    if concept_cam_dir:
        cal_cam_specs.insert(0, ("cal_concept", tuple(float(v) for v in concept_cam_dir), True))
    # The per-part masks are consumed only by the authored palette and
    # crop checks. With embedded procedural materials, retain the actual
    # concept render plus every requested studio and sun camera.
    need_domains = bool(material_plan or opts.get("savePartRenders") or mode == "concept_check")
    if not need_domains:
        cal_cam_specs = [spec for spec in cal_cam_specs if spec[0] == "cal_concept"]
    _setup_lighting("neutral_cal", center, longest)
    cal_renders, id_maps = [], []
    any_emissive = any(_object_emissive_strength(o) > 1e-4 for o in objs)
    unlit_base_renders: list[np.ndarray | None] = []
    emission_renders: list[np.ndarray | None] = []
    for cname, cdir, is_ortho in cal_cam_specs:
        cam = _make_camera(cname, center, cdir, size, ortho=is_ortho)
        concept_frame = out_dir / "cal_concept.png" if cname == "cal_concept" else None
        if concept_frame:
            _fit_concept_camera(cam, cdir, size, opts.get("conceptProjection"))
        cal_renders.append(_render_to_array(cam, cal_res, samples=12, transparent=True, denoise=False,
                                            out_png=concept_frame))
        if concept_frame and mode == "quick":
            # Match assembly review. Keep the raw calibration pixels above
            # for colour measurement and never denoise the part ID mask.
            _render_to_array(cam, 640, samples=12, transparent=True, denoise=True,
                             out_png=out_dir / "concept_lit.png")
        if need_domains:
            id_maps.append(_render_part_id_map(objs, cam, cal_res))
        if opts.get("savePartRenders") and any_emissive:
            unlit_base_renders.append(_render_unlit_channel_map(objs, cam, cal_res, channel="base"))
            emission_renders.append(_render_unlit_channel_map(objs, cam, cal_res, channel="emission"))
        else:
            unlit_base_renders.append(None)
            emission_renders.append(None)
        bpy.data.objects.remove(cam, do_unlink=True)

    part_de, de_failures = _measure_part_palette_delta_e(objs, cal_renders, id_maps, material_plan)

    # Optionally save cropped neutral-light renders per part (for per-part concept crop comparison)
    part_render_paths: dict[str, dict[str, Any]] = {}
    if opts.get("savePartRenders"):
        import re as _re
        pr_dir = out_dir / "part_renders"
        pr_dir.mkdir(parents=True, exist_ok=True)
        for idx, ob in enumerate(objs, start=1):
            best = None
            for view_i, (rgb_a, id_m) in enumerate(zip(cal_renders, id_maps)):
                m = (id_m == idx) & (rgb_a[:, :, 3] > 0.95)
                cnt = int(m.sum())
                if cnt < 16:
                    continue
                # Prefer concept camera view (index 0 when concept_cam_dir is given) if visible
                score = cnt * (4 if (concept_cam_dir and view_i == 0) else 1)
                if best is None or score > best[0]:
                    best = (score, view_i, rgb_a, m)
            if best is None:
                continue
            _, best_vi, rgb_a, m = best
            ys, xs = np.where(m)
            pad = 4
            y0, y1 = max(0, int(ys.min()) - pad), min(rgb_a.shape[0], int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(rgb_a.shape[1], int(xs.max()) + pad + 1)
            crop_rgb = np.clip(np.rint(rgb_a[y0:y1, x0:x1, :3] * 255.0), 0, 255).astype(np.uint8)
            crop_m = (m[y0:y1, x0:x1].astype(np.uint8) * 255)
            crop_m3 = np.repeat(crop_m[:, :, None], 3, axis=-1)
            safe = _re.sub(r"[^A-Za-z0-9_.-]+", "_", ob.name)
            rp = pr_dir / f"{safe}.png"
            mp = pr_dir / f"{safe}_mask.png"
            rp.write_bytes(studio_materials.encode_png_rgb(crop_rgb))
            mp.write_bytes(studio_materials.encode_png_rgb(crop_m3))
            rec: dict[str, Any] = {"rgbPath": str(rp), "maskPath": str(mp)}
            em_st = _object_emissive_strength(ob)
            if em_st > 1e-4 and unlit_base_renders[best_vi] is not None and emission_renders[best_vi] is not None:
                ub_crop = np.clip(np.rint(unlit_base_renders[best_vi][y0:y1, x0:x1, :3] * 255.0), 0, 255).astype(np.uint8)
                em_crop = np.clip(np.rint(emission_renders[best_vi][y0:y1, x0:x1, :3] * 255.0), 0, 255).astype(np.uint8)
                ubp = pr_dir / f"{safe}_unlit_base.png"
                emp = pr_dir / f"{safe}_emission.png"
                ubp.write_bytes(studio_materials.encode_png_rgb(ub_crop))
                emp.write_bytes(studio_materials.encode_png_rgb(em_crop))
                rec["unlitBasePath"] = str(ubp)
                rec["emissionPath"] = str(emp)
                rec["emissiveStrength"] = round(float(em_st), 4)
            part_render_paths[ob.name] = rec

    # 2. Beauty renders under Neutral Studio Environment and Warm Low Sun (skipped in concept_check-only mode)
    rendered_paths: dict[str, dict[str, str]] = {"neutral": {}, "warm_sun": {}}
    if mode != "concept_check":
        for light_mode in ("neutral", "warm_sun"):
            _setup_lighting(light_mode, center, longest)
            for cname, cdir, is_ortho in cam_specs:
                cam = _make_camera(f"{light_mode}_{cname}", center, cdir, size, ortho=is_ortho)
                png_path = out_dir / light_mode / f"{cname}.png"
                _render_to_array(cam, res, samples=samples, transparent=False, denoise=True, out_png=png_path)
                rendered_paths[light_mode][cname] = str(png_path)
                bpy.data.objects.remove(cam, do_unlink=True)

    failures = []
    if untextured:
        failures.append(f"Untextured parts: {', '.join(untextured)}")
    failures.extend(de_failures)

    report = {
        "passed": len(failures) == 0,
        "failures": failures,
        "untexturedParts": untextured,
        "parts": part_de,
        "partRenders": part_render_paths,
        "renders": rendered_paths,
        "renderBackend": _renderer,
        "renderSeconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "light_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
