"""Blender background GLB inspection and refinement bridge.

Invoked as:
    blender --background --factory-startup --python-exit-code 1 \
        --python bridges/blender_refine.py -- input.glb output.glb JSON_ARG

Uses the Python modules shipped with Blender, including NumPy.
Emits a single structured JSON line prefixed with ``ASTUDIO_RESULT ``.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from typing import Any, Optional

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

RESULT_PREFIX = "ASTUDIO_RESULT"

SUPPORTED_OPS = frozenset({
    "inspect",
    "normalize",
    "decimate",
    "smooth",
    "shade_smooth",
    "recalc_normals",
    "merge_vertices",
    "smart_uv",
    "subdivide",
    "material_color",
    "quad_retopo",
})

MIN_DECIMATE_RATIO = 0.01
MAX_DECIMATE_RATIO = 1.0

MIN_MERGE_DISTANCE = 1e-7
MAX_MERGE_DISTANCE = 0.1
DEFAULT_MERGE_DISTANCE = 1e-4

MIN_NORMALIZE_HEIGHT = 1e-4
MAX_NORMALIZE_HEIGHT = 1000.0
DEFAULT_NORMALIZE_HEIGHT = 1.0

MIN_SUBDIV_LEVEL = 1
MAX_SUBDIV_LEVEL = 2
MAX_SUBDIV_INPUT_TRIS = 100_000
MAX_SUBDIV_INPUT_VERTS = 100_000
MAX_SUBDIV_ESTIMATED_TRIS = 400_000

MIN_SMART_UV_ANGLE_DEG = 1.0
MAX_SMART_UV_ANGLE_DEG = 89.0
DEFAULT_SMART_UV_ANGLE_DEG = 66.0
DEFAULT_SMART_UV_MARGIN = 0.02
MAX_SMART_UV_MARGIN = 0.5
MISS_RATIO_LIMIT = 0.002

HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


class RefineError(Exception):
    """Raised for invalid inputs, preconditions, or refinement failures."""


class QuadSolveError(RefineError):
    """The native and voxel solvers both rejected this geometry."""


def _emit_result(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    print(f"{RESULT_PREFIX} {line}", flush=True)


def _filter_op_kwargs(op: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs supported by the running Blender version's operator."""
    try:
        props = op.get_rna_type().properties
        valid = {prop.identifier for prop in props}
    except AttributeError:  # Non-Blender operator callable without RNA metadata
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in valid}


def _get_param(
    params: dict[str, Any],
    names: tuple[str, ...],
    default: Any = None,
) -> Any:
    found: list[tuple[str, Any]] = [
        (name, params[name]) for name in names if name in params and params[name] is not None
    ]
    if len(found) > 1:
        keys = ", ".join(name for name, _ in found)
        raise RefineError(f"Conflicting parameter aliases provided: {keys}.")
    if len(found) == 1:
        return found[0][1]
    return default


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise RefineError(f"Parameter '{name}' must be a boolean.")
    return value


def _validate_float(
    value: Any,
    name: str,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RefineError(f"Parameter '{name}' must be a finite number.")
    num = float(value)
    if not math.isfinite(num):
        raise RefineError(f"Parameter '{name}' must be a finite number.")
    if min_val is not None and num < min_val:
        raise RefineError(f"Parameter '{name}' ({num}) must be >= {min_val}.")
    if max_val is not None and num > max_val:
        raise RefineError(f"Parameter '{name}' ({num}) must be <= {max_val}.")
    return num


def _validate_int(
    value: Any,
    name: str,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RefineError(f"Parameter '{name}' must be an integer.")
    if min_val is not None and value < min_val:
        raise RefineError(f"Parameter '{name}' ({value}) must be >= {min_val}.")
    if max_val is not None and value > max_val:
        raise RefineError(f"Parameter '{name}' ({value}) must be <= {max_val}.")
    return value


def _validate_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RefineError(f"Parameter '{name}' must be a non-empty string.")
    return value


def _srgb_channel_to_linear(channel: float) -> float:
    if channel <= 0.04045:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4


def _linear_channel_to_srgb(channel: float) -> float:
    c = max(0.0, min(1.0, float(channel)))
    if c <= 0.0031308:
        return c * 12.92
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _parse_hex_to_linear_rgba(
    hex_value: Any,
) -> tuple[float, float, float, Optional[float]]:
    text = _validate_nonempty_str(hex_value, "color").strip()
    if not HEX_COLOR_RE.fullmatch(text):
        raise RefineError(
            f"Invalid hex color '{text}'. Expected #RGB, #RRGGBB, or #RRGGBBAA."
        )
    digits = text[1:] if text.startswith("#") else text
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    r_srgb = int(digits[0:2], 16) / 255.0
    g_srgb = int(digits[2:4], 16) / 255.0
    b_srgb = int(digits[4:6], 16) / 255.0
    alpha: Optional[float] = None
    if len(digits) == 8:
        alpha = int(digits[6:8], 16) / 255.0
    return (
        _srgb_channel_to_linear(r_srgb),
        _srgb_channel_to_linear(g_srgb),
        _srgb_channel_to_linear(b_srgb),
        alpha,
    )


def _linear_rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    vals = [int(round(_linear_channel_to_srgb(c) * 255.0)) for c in rgb]
    return "#{:02x}{:02x}{:02x}".format(*vals)


def _parse_cli_args(argv: list[str]) -> tuple[str, str, dict[str, Any]]:
    if "--" not in argv:
        raise RefineError(
            "Missing '--' separator (expected: input.glb output.glb JSON_ARG)."
        )
    args = argv[argv.index("--") + 1 :]
    if len(args) != 3:
        raise RefineError(
            f"Expected 3 arguments after '--' (input.glb output.glb JSON_ARG), got {len(args)}."
        )
    input_path, output_path, raw_json = args
    if not input_path.strip():
        raise RefineError("Input GLB path must be non-empty.")
    try:
        params = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise RefineError(f"Invalid JSON_ARG: {exc.msg} (pos {exc.pos}).") from exc
    if not isinstance(params, dict):
        raise RefineError("JSON_ARG must be a JSON object.")
    return input_path, output_path, params


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _import_glb(input_path: str) -> None:
    if not os.path.isfile(input_path):
        raise RefineError(f"Input file does not exist: {input_path}")
    if os.path.getsize(input_path) < 12:
        raise RefineError(f"Input file is too small to be a valid GLB: {input_path}")
    if not hasattr(bpy.ops.import_scene, "gltf"):
        raise RefineError("Blender glTF importer (bpy.ops.import_scene.gltf) is unavailable.")
    try:
        # Custom bone display meshes are editor helpers, not refinement targets.
        result = bpy.ops.import_scene.gltf(**_filter_op_kwargs(
            bpy.ops.import_scene.gltf, {"filepath": input_path, "disable_bone_shape": True},
        ))
    except Exception as exc:
        raise RefineError(f"Failed to import GLB '{input_path}': {exc}") from exc
    if "FINISHED" not in result:
        raise RefineError(f"GLB import did not finish cleanly (result={result}).")
    bpy.context.view_layer.update()


def _ensure_object_mode() -> None:
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _get_mesh_objects() -> list[Any]:
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def _mesh_triangle_count(mesh: Any) -> int:
    mesh.calc_loop_triangles()
    return len(mesh.loop_triangles)


def _has_shape_keys(mesh: Any) -> bool:
    return bool(mesh.shape_keys and len(mesh.shape_keys.key_blocks) > 0)


def _find_principled_bsdf(mat: Any) -> Any:
    if mat is None:
        return None
    node_tree = getattr(mat, "node_tree", None)
    if node_tree is None:
        return None
    for node in node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def _ensure_material_nodes(mat: Any) -> Any:
    node_tree = getattr(mat, "node_tree", None)
    if node_tree is None:
        try:
            mat.use_nodes = True
        except Exception as exc:
            raise RefineError(
                f"Unable to enable shader node tree on material '{mat.name}': {exc}"
            ) from exc
        node_tree = mat.node_tree
    if node_tree is None:
        raise RefineError(f"Material '{mat.name}' has no shader node tree.")
    return node_tree


def _object_world_bounds(
    obj: Any,
    depsgraph: Any,
) -> Optional[tuple[Vector, Vector]]:
    obj_eval = obj.evaluated_get(depsgraph)
    temp_mesh = obj_eval.to_mesh()
    try:
        if temp_mesh is None or len(temp_mesh.vertices) == 0:
            return None
        mat_world = obj_eval.matrix_world
        min_x = math.inf
        min_y = math.inf
        min_z = math.inf
        max_x = -math.inf
        max_y = -math.inf
        max_z = -math.inf
        for vert in temp_mesh.vertices:
            co = mat_world @ vert.co
            if co.x < min_x:
                min_x = co.x
            if co.y < min_y:
                min_y = co.y
            if co.z < min_z:
                min_z = co.z
            if co.x > max_x:
                max_x = co.x
            if co.y > max_y:
                max_y = co.y
            if co.z > max_z:
                max_z = co.z
        return Vector((min_x, min_y, min_z)), Vector((max_x, max_y, max_z))
    finally:
        obj_eval.to_mesh_clear()


def _bounds_dict(min_v: Vector, max_v: Vector) -> dict[str, list[float]]:
    size = max_v - min_v
    center = (min_v + max_v) * 0.5
    return {
        "min": [float(min_v.x), float(min_v.y), float(min_v.z)],
        "max": [float(max_v.x), float(max_v.y), float(max_v.z)],
        "size": [float(size.x), float(size.y), float(size.z)],
        "center": [float(center.x), float(center.y), float(center.z)],
    }


def _scene_world_bounds(mesh_objects: list[Any]) -> Optional[dict[str, list[float]]]:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    g_min: Optional[Vector] = None
    g_max: Optional[Vector] = None
    for obj in mesh_objects:
        bounds = _object_world_bounds(obj, depsgraph)
        if bounds is None:
            continue
        b_min, b_max = bounds
        if g_min is None:
            g_min = b_min.copy()
            g_max = b_max.copy()
        else:
            g_min.x = min(g_min.x, b_min.x)
            g_min.y = min(g_min.y, b_min.y)
            g_min.z = min(g_min.z, b_min.z)
            g_max.x = max(g_max.x, b_max.x)
            g_max.y = max(g_max.y, b_max.y)
            g_max.z = max(g_max.z, b_max.z)
    if g_min is None or g_max is None:
        return None
    return _bounds_dict(g_min, g_max)


def _describe_material(mat: Any) -> dict[str, Any]:
    bsdf = _find_principled_bsdf(mat)
    base_color_linear: Optional[list[float]] = None
    base_color_hex: Optional[str] = None
    has_base_color_texture = False
    if bsdf is not None:
        bc_input = bsdf.inputs.get("Base Color")
        if bc_input is not None:
            val = list(bc_input.default_value)
            base_color_linear = [float(c) for c in val[:4]]
            base_color_hex = _linear_rgb_to_hex((val[0], val[1], val[2]))
            has_base_color_texture = bool(bc_input.is_linked)
    return {
        "name": mat.name,
        "users": int(mat.users),
        "base_color_linear": base_color_linear,
        "base_color_hex": base_color_hex,
        "has_base_color_texture": has_base_color_texture,
    }


def _snapshot_scene() -> dict[str, Any]:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh_objects = _get_mesh_objects()
    parts: list[dict[str, Any]] = []
    total_verts = 0
    total_polys = 0
    total_tris = 0
    g_min: Optional[Vector] = None
    g_max: Optional[Vector] = None
    used_materials: dict[str, Any] = {}

    for obj in mesh_objects:
        mesh = obj.data
        verts = len(mesh.vertices)
        polys = len(mesh.polygons)
        tris = _mesh_triangle_count(mesh)
        total_verts += verts
        total_polys += polys
        total_tris += tris

        part_bounds_raw = _object_world_bounds(obj, depsgraph)
        part_bounds: Optional[dict[str, list[float]]] = None
        if part_bounds_raw is not None:
            b_min, b_max = part_bounds_raw
            part_bounds = _bounds_dict(b_min, b_max)
            if g_min is None:
                g_min = b_min.copy()
                g_max = b_max.copy()
            else:
                g_min.x = min(g_min.x, b_min.x)
                g_min.y = min(g_min.y, b_min.y)
                g_min.z = min(g_min.z, b_min.z)
                g_max.x = max(g_max.x, b_max.x)
                g_max.y = max(g_max.y, b_max.y)
                g_max.z = max(g_max.z, b_max.z)

        mat_slots: list[dict[str, Any]] = []
        for idx, slot in enumerate(obj.material_slots):
            mat = slot.material
            if mat is not None:
                used_materials[mat.name] = mat
            mat_slots.append({
                "slot_index": idx,
                "name": mat.name if mat is not None else None,
                "users": int(mat.users) if mat is not None else 0,
            })

        armature_mods = [
            mod.object.name
            for mod in obj.modifiers
            if mod.type == "ARMATURE" and mod.object is not None
        ]
        uv_layers = [uv.name for uv in mesh.uv_layers]
        parts.append({
            "name": obj.name,
            "data_name": mesh.name,
            "parent": obj.parent.name if obj.parent is not None else None,
            "vertices": verts,
            "polygons": polys,
            "triangles": tris,
            "materials": mat_slots,
            "uv_layers": uv_layers,
            "has_uvs": len(uv_layers) > 0,
            "has_vertex_groups": len(obj.vertex_groups) > 0,
            "has_shape_keys": _has_shape_keys(mesh),
            "armature_modifiers": armature_mods,
            "is_multi_user": mesh.users > 1,
            "bounds_world": part_bounds,
        })

    armatures = [
        {"name": obj.name, "bone_count": len(obj.data.bones)}
        for obj in bpy.context.scene.objects
        if obj.type == "ARMATURE" and obj.data is not None
    ]
    actions = [act.name for act in bpy.data.actions]
    hierarchy = [
        {
            "name": obj.name,
            "type": obj.type,
            "parent": obj.parent.name if obj.parent is not None else None,
        }
        for obj in bpy.context.scene.objects
    ]
    materials_list = [
        _describe_material(mat) for _, mat in sorted(used_materials.items())
    ]

    return {
        "mesh_count": len(mesh_objects),
        "total_vertices": total_verts,
        "total_polygons": total_polys,
        "total_triangles": total_tris,
        "material_count": len(materials_list),
        "armature_count": len(armatures),
        "action_count": len(actions),
        "has_rig": len(armatures) > 0,
        "has_animations": len(actions) > 0,
        "bounds_world": _bounds_dict(g_min, g_max) if (g_min and g_max) else None,
        "part_names": [p["name"] for p in parts],
        "parts": parts,
        "materials": materials_list,
        "armatures": armatures,
        "actions": actions,
        "hierarchy": hierarchy,
    }


def _resolve_target_meshes(
    params: dict[str, Any],
    mesh_objects: list[Any],
) -> tuple[list[Any], bool]:
    """Resolve target mesh objects from part/part_name/object/parts params."""
    if not mesh_objects:
        raise RefineError("Scene contains no mesh objects.")

    single = _get_param(params, ("part", "part_name", "object"))
    multi = params.get("parts")
    if single is not None and multi is not None:
        raise RefineError("Specify either 'part'/'part_name' or 'parts', not both.")

    mesh_by_name = {obj.name: obj for obj in mesh_objects}
    all_names = sorted(mesh_by_name.keys())

    if single is None and multi is None:
        return list(mesh_objects), True

    if single is not None:
        name = _validate_nonempty_str(single, "part")
        if name in ("all", "*"):
            return list(mesh_objects), True
        if name not in mesh_by_name:
            raise RefineError(
                f"Unknown mesh part '{name}'. Available parts: {all_names}."
            )
        return [mesh_by_name[name]], False

    if not isinstance(multi, list) or len(multi) == 0:
        raise RefineError("Parameter 'parts' must be a non-empty list of mesh names.")
    selected: list[Any] = []
    seen: set[str] = set()
    for idx, item in enumerate(multi):
        name = _validate_nonempty_str(item, f"parts[{idx}]")
        if name not in mesh_by_name:
            raise RefineError(
                f"Unknown mesh part '{name}'. Available parts: {all_names}."
            )
        if name not in seen:
            selected.append(mesh_by_name[name])
            seen.add(name)
    return selected, len(selected) == len(mesh_objects)


def _ensure_unique_mesh_data(obj: Any) -> bool:
    if obj.data.users > 1:
        obj.data = obj.data.copy()
        return True
    return False


def _select_only(obj: Any) -> tuple[bool, bool]:
    _ensure_object_mode()
    prev_hide_viewport = bool(obj.hide_viewport)
    prev_hide_select = bool(obj.hide_select)
    if prev_hide_viewport:
        obj.hide_viewport = False
    if prev_hide_select:
        obj.hide_select = False
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return prev_hide_viewport, prev_hide_select


def _restore_visibility(
    obj: Any,
    prev_hide_viewport: bool,
    prev_hide_select: bool,
) -> None:
    obj.hide_viewport = prev_hide_viewport
    obj.hide_select = prev_hide_select


def _apply_modifier_at_top(obj: Any, mod: Any) -> None:
    """Move modifier to index 0 and apply it without baking Armature modifiers."""
    prev_vp, prev_sel = _select_only(obj)
    try:
        if len(obj.modifiers) > 1:
            bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
        res = bpy.ops.object.modifier_apply(modifier=mod.name)
        if "FINISHED" not in res:
            raise RefineError(
                f"Failed to apply modifier '{mod.name}' on '{obj.name}' (result={res})."
            )
    except RefineError:
        raise
    except Exception as exc:
        raise RefineError(
            f"Failed to apply modifier '{mod.name}' on '{obj.name}': {exc}"
        ) from exc
    finally:
        _restore_visibility(obj, prev_vp, prev_sel)


def _op_normalize(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    if not mesh_objects:
        raise RefineError("Scene contains no mesh objects to normalize.")
    target_height = _validate_float(
        _get_param(
            params,
            ("target_height", "height", "height_meters"),
            DEFAULT_NORMALIZE_HEIGHT,
        ),
        "target_height",
        min_val=MIN_NORMALIZE_HEIGHT,
        max_val=MAX_NORMALIZE_HEIGHT,
    )
    center_base = _validate_bool(params.get("center_base", True), "center_base")

    bounds_before = _scene_world_bounds(mesh_objects)
    if bounds_before is None:
        raise RefineError("Cannot normalize: mesh objects contain no vertices.")

    min_x, min_y, min_z = bounds_before["min"]
    max_x, max_y, max_z = bounds_before["max"]
    current_height = max_z - min_z
    if current_height <= 1e-8:
        raise RefineError(
            f"Cannot normalize: asset height ({current_height}) is degenerate."
        )

    scale = target_height / current_height
    if center_base:
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        norm_matrix = Matrix.Diagonal((scale, scale, scale, 1.0)) @ Matrix.Translation(
            Vector((-cx, -cy, -min_z))
        )
    else:
        norm_matrix = Matrix.Diagonal((scale, scale, scale, 1.0))

    root_objects = [obj for obj in bpy.context.scene.objects if obj.parent is None]
    animated_roots = [
        obj
        for obj in root_objects
        if obj.animation_data is not None and obj.animation_data.action is not None
    ]
    used_wrapper_root = False
    if animated_roots:
        norm_root = bpy.data.objects.new("AStudioNormalizeRoot", None)
        bpy.context.scene.collection.objects.link(norm_root)
        norm_root.matrix_world = norm_matrix
        for root in root_objects:
            root.parent = norm_root
            root.matrix_parent_inverse = Matrix.Identity(4)
        used_wrapper_root = True
        limitations.append(
            "Root object animations detected; added parent empty 'AStudioNormalizeRoot' "
            "so keyframes remain intact while scaling/centering the hierarchy."
        )
    else:
        for root in root_objects:
            root.matrix_world = norm_matrix @ root.matrix_world

    if any(obj.type == "ARMATURE" for obj in bpy.context.scene.objects):
        limitations.append(
            "Rigged hierarchy normalized via uniform root transform to preserve bone "
            "rest poses and skinning; root-motion translation distances scale uniformly."
        )

    bpy.context.view_layer.update()
    bounds_after = _scene_world_bounds(mesh_objects)
    if bounds_after is None:
        raise RefineError("Normalization consistency check failed: bounds unavailable.")
    after_height = bounds_after["size"][2]
    if abs(after_height - target_height) > max(1e-3, target_height * 1e-3):
        raise RefineError(
            f"Normalization consistency check failed: height={after_height:.6f}, "
            f"expected {target_height:.6f}."
        )
    if center_base:
        after_cx, after_cy, _ = bounds_after["center"]
        after_min_z = bounds_after["min"][2]
        tol = max(1e-3, target_height * 1e-3)
        if abs(after_cx) > tol or abs(after_cy) > tol or abs(after_min_z) > tol:
            raise RefineError(
                "Normalization consistency check failed: asset not centered at base."
            )

    return {
        "targeted_parts": [obj.name for obj in mesh_objects],
        "target_height_meters": target_height,
        "center_base": center_base,
        "scale_factor": scale,
        "used_wrapper_root": used_wrapper_root,
        "bounds_before": bounds_before,
        "bounds_after": bounds_after,
    }


def _img_to_rgba(img: Any) -> np.ndarray:
    w, h = int(img.size[0]), int(img.size[1])
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape((h, w, 4))


def _rgba_to_img(img: Any, arr: np.ndarray, *, pack=True) -> None:
    img.file_format = "PNG"
    np.clip(arr, 0.0, 1.0, out=arr)
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.update()
    if pack:
        img.pack()


def _find_upstream_image_node(socket: Any, visited: set[int] | None = None) -> Any:
    if visited is None:
        visited = set()
    if not socket or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.as_pointer() in visited:
        return None
    visited.add(node.as_pointer())
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node
    for inp in node.inputs:
        found = _find_upstream_image_node(inp, visited)
        if found is not None:
            return found
    return None


def _image_node(tree, image):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    return node


def _noncolor_image(name, width, height, *, float_buffer=False):
    image = bpy.data.images.new(name, width=width, height=height, alpha=False, is_data=True,
                                float_buffer=float_buffer)
    image.colorspace_settings.name = "Non-Color"
    image.file_format = "PNG"
    return image


def _wire_occlusion(mat, socket):
    tree = mat.node_tree
    name = "glTF Material Output"
    group = bpy.data.node_groups.get(name) or bpy.data.node_groups.new(name, "ShaderNodeTree")
    if not group.interface.items_tree.get("Occlusion"):
        group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    output = next((n for n in tree.nodes if n.type == "GROUP" and n.node_tree == group), None)
    if output is None:
        output = tree.nodes.new("ShaderNodeGroup")
        output.node_tree = group
    tree.links.new(socket, output.inputs["Occlusion"])


def _prepare_materials(obj, *, needs_uv, sharp_angle=None):
    _ensure_unique_mesh_data(obj)
    if needs_uv and not obj.data.uv_layers:
        _op_smart_uv({"sharpAngle": sharp_angle}, [obj], [])
    if not obj.material_slots:
        obj.data.materials.append(bpy.data.materials.new(obj.name + "_Material"))
    # Different objects can use the same material with overlapping UV atlases.
    for slot in obj.material_slots:
        if slot.material is None:
            slot.material = bpy.data.materials.new(obj.name + "_Material")
        elif slot.material.users > 1:
            slot.material = slot.material.copy()
        _ensure_material_nodes(slot.material)


@contextmanager
def _cycles_rest_pose(samples=16):
    scene = bpy.context.scene
    cycles = scene.cycles
    settings = scene.render.engine, cycles.device, cycles.samples, cycles.use_denoising
    modifiers = [(m, m.show_viewport, m.show_render) for obj in scene.objects
                 for m in obj.modifiers if m.type == "ARMATURE"]
    rigs = {obj.data: obj.data.pose_position for obj in scene.objects if obj.type == "ARMATURE"}
    try:
        scene.render.engine = "CYCLES"
        cycles.device = "CPU"
        cycles.samples = samples
        cycles.use_denoising = False
        for m, _, _ in modifiers:
            m.show_viewport = m.show_render = False
        for rig in rigs:
            rig.pose_position = "REST"
        bpy.context.view_layer.update()
        yield
    finally:
        for m, viewport, render in modifiers:
            m.show_viewport, m.show_render = viewport, render
        for rig, pose in rigs.items():
            rig.pose_position = pose
        scene.render.engine, cycles.device, cycles.samples, cycles.use_denoising = settings
        bpy.context.view_layer.update()


def _bake_margin(resolution):
    return max(8, resolution // 128)


def _bake_cycles_map(obj, kind, resolution, source=None, *, projection=None,
                     extrusion=0.0, max_ray_distance=0.0, cage=None):
    """One bake invocation covers every material slot with its own target atlas."""
    maps = {}
    for slot in obj.material_slots:
        mat = slot.material
        if mat in maps:
            continue
        width = height = resolution
        bsdf = _find_principled_bsdf(mat)
        base = bsdf and _find_upstream_image_node(bsdf.inputs["Base Color"])
        if projection is not None:
            width, height = projection[1].size if mat == projection[0] else (4, 4)
        elif kind == "NORMAL" and source:
            source_bsdf = _find_principled_bsdf(source.material_slots[slot.slot_index].material)
            detail = source_bsdf and _find_upstream_image_node(source_bsdf.inputs["Normal"])
            if detail:
                width, height = max(width, detail.image.size[0]), max(height, detail.image.size[1])
        elif source is None and base:
            scale = min(1.0, resolution / max(base.image.size))
            width, height = [max(1, round(size * scale)) for size in base.image.size]
        image = _noncolor_image(f"{obj.name}_{mat.name}_{kind}", width, height,
                                float_buffer=kind == "NORMAL")
        if projection and mat == projection[0]:
            image.colorspace_settings.name = projection[1].colorspace_settings.name
        node = _image_node(mat.node_tree, image)
        mat.node_tree.nodes.active = node
        maps[mat] = node
    visibility = _select_only(obj)
    casts_shadow = obj.visible_shadow
    try:
        if source:
            source.select_set(True)
            obj.visible_shadow = False  # The overlapping receiver must not occlude its source.
        with _cycles_rest_pose(samples=16 if kind == "AO" else 1):
            kwargs = dict(
                type=kind, target="IMAGE_TEXTURES", margin=_bake_margin(resolution),
                margin_type="EXTEND", use_selected_to_active=bool(source),
                use_clear=True, normal_space="TANGENT",
                uv_layer=next(layer.name for layer in obj.data.uv_layers if layer.active_render),
                use_cage=cage is not None, cage_object=cage.name if cage else "",
                cage_extrusion=extrusion, max_ray_distance=max_ray_distance,
            )
            result = bpy.ops.object.bake(**_filter_op_kwargs(bpy.ops.object.bake, kwargs))
            if "FINISHED" not in result:
                raise RefineError(f"{kind} bake failed on {obj.name}: {result}")
    finally:
        obj.visible_shadow = casts_shadow
        _restore_visibility(obj, *visibility)
    return maps


def _finish_ao(maps, strength, *, pack_with_mr=False):
    for mat, node in maps.items():
        pixels = _img_to_rgba(node.image)
        pixels[:, :, :3] = np.clip(pixels[:, :, :3], 0, 1) ** strength
        if pack_with_mr:
            bsdf = _find_principled_bsdf(mat)
            mr = bsdf and _find_upstream_image_node(bsdf.inputs["Metallic"])
            if (mr and mr == _find_upstream_image_node(bsdf.inputs["Roughness"])
                    and tuple(mr.image.size) == tuple(node.image.size)):
                # glTF ORM: copy the authored G/B channels unchanged to the AO atlas.
                pixels[:, :, 1:3] = _img_to_rgba(mr.image)[:, :, 1:3]
                mr.image = node.image
        _rgba_to_img(node.image, pixels)
        _wire_occlusion(mat, node.outputs["Color"])


def _resize_pixels(pixels, width, height):
    """Bilinear sampling at texel centers in stripes to bound peak memory."""
    h, w = pixels.shape[:2]
    if (width, height) == (w, h):
        return pixels
    x = np.clip((np.arange(width) + 0.5) * w / width - 0.5, 0, w - 1)
    y = np.clip((np.arange(height) + 0.5) * h / height - 0.5, 0, h - 1)
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx = (x - x0).astype(np.float32)[None, :, None]
    out = np.empty((height, width, pixels.shape[2]), dtype=np.float32)
    for start in range(0, height, 64):
        rows = slice(start, min(start + 64, height))
        top, bottom = y0[rows, None], y1[rows, None]
        dy = (y[rows] - y0[rows]).astype(np.float32)[:, None, None]
        out[rows] = ((pixels[top, x0] * (1 - dx) + pixels[top, x1] * dx) * (1 - dy)
                     + (pixels[bottom, x0] * (1 - dx) + pixels[bottom, x1] * dx) * dy)
    return out


def _blend_baked_normal(macro, detail, strength):
    # RNM rotates the detail vector into the baked geometry's tangent frame.
    detail_pixels = _img_to_rgba(detail)
    h, w = detail_pixels.shape[:2]
    width, height = max(w, macro.size[0]), max(h, macro.size[1])
    pixels = _resize_pixels(_img_to_rgba(macro), width, height)
    detail_pixels = _resize_pixels(detail_pixels, width, height)
    for start in range(0, height, 64):
        rgb = pixels[start:start+64, :, :3]
        t = rgb * 2 - 1
        t[:, :, 2] += 1
        u = detail_pixels[start:start+64, :, :3] * 2 - 1
        u[:, :, :2] *= -strength
        r = t * (np.sum(t * u, axis=2, keepdims=True) / np.maximum(t[:, :, 2:], 1e-5)) - u
        rgb[:] = 0.5 + 0.5 * r / np.maximum(np.linalg.norm(r, axis=2, keepdims=True), 1e-5)
    if tuple(macro.size) != (width, height):
        macro.scale(width, height)
    _rgba_to_img(macro, pixels, pack=False)


def _pack_normal_png(image):
    # pack() on a generated float image implicitly selects EXR. Save as data PNG
    # first so the glTF exporter embeds the original 16-bit channels verbatim.
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        image.file_format = "PNG"
        image.filepath_raw = path
        image.save()
        image.pack()
        image.filepath_raw = "//" + bpy.path.clean_name(image.name) + ".png"
    finally:
        os.unlink(path)


def _adaptive_extrusion(low, high, span):
    """Measure in world units on the rest meshes used by the selected-to-active bake."""
    tree = BVHTree.FromPolygons([high.matrix_world @ v.co for v in high.data.vertices],
                                [p.vertices[:] for p in high.data.polygons])
    distances = []
    # Collapsed vertices can still lie on the master while face interiors cut across it.
    for elements, attribute in ((low.data.vertices, "co"), (low.data.polygons, "center")):
        stride = max(1, math.ceil(len(elements) / 4096))
        for i in range(0, len(elements), stride):
            point = low.matrix_world @ getattr(elements[i], attribute)
            distance = tree.find_nearest(point)[3]
            if distance is not None:
                distances.append(distance)
    deviation = float(np.percentile(distances, 99)) if distances else 0.0
    return min(span * 0.2, deviation * 1.25 + span * 0.002)


@contextmanager
def _bake_cage(obj, distance, enabled):
    if not enabled:
        yield None
        return
    mesh = obj.data.copy()
    cage = bpy.data.objects.new(obj.name + "_BakeCage", mesh)
    try:
        bpy.context.collection.objects.link(cage)
        # Displace in world units even when the receiver has non-uniform scale.
        mesh.transform(obj.matrix_world)
        for face in mesh.polygons:
            face.use_smooth = True
        for edge in mesh.edges:
            edge.use_edge_sharp = False
        displace = cage.modifiers.new("Bake offset", "DISPLACE")
        displace.direction = "NORMAL"
        displace.mid_level = 0.0
        mirrored = obj.matrix_world.to_3x3().determinant() < 0
        displace.strength = -distance if mirrored else distance
        _apply_modifier_at_top(cage, displace)
        cage.data.transform(obj.matrix_world.inverted_safe())
        cage.matrix_world = obj.matrix_world
        cage.hide_render = True
        yield cage
    finally:
        mesh = cage.data  # Applying the modifier can replace the mesh datablock.
        bpy.data.objects.remove(cage, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def _normal_quality(maps, covered=None):
    errors = low_blue = total = 0
    for node in maps.values():
        blue = _img_to_rgba(node.image)[:, :, 2]
        if covered is not None:
            blue = blue[covered]
        errors += np.count_nonzero(blue < 0.05)
        low_blue += np.count_nonzero(blue < 0.5)
        total += blue.size
    return float(errors / total), float(low_blue / total)


def _discard_maps(maps):
    for mat, node in maps.items():
        image = node.image
        mat.node_tree.nodes.remove(node)
        bpy.data.images.remove(image)


def _bake_lod_maps(obj, source, resolution, *, extrusion=None, max_ray_distance=0.0, use_cage=False):
    # For an ordinary UV0 detail map, bake geometric normals alone and compose at
    # native detail resolution. For mapped/secondary UVs, let Cycles project
    # the source's shaded normals (including its original normal graph).
    details = {}
    for slot in source.material_slots:
        mat = slot.material
        bsdf = _find_principled_bsdf(mat)
        if bsdf is None:
            continue
        socket = bsdf.inputs["Normal"]
        if not socket.is_linked:
            continue
        link = socket.links[0]
        normal = link.from_node
        if normal.type != "NORMAL_MAP" or normal.space != "TANGENT" or not normal.inputs["Color"].is_linked:
            continue
        texture = normal.inputs["Color"].links[0].from_node
        if (texture.type == "TEX_IMAGE" and texture.image and not texture.inputs["Vector"].is_linked
                and normal.uv_map in ("", obj.data.uv_layers.active.name)
                and not normal.inputs["Strength"].is_linked):
            details[slot.slot_index] = texture.image, normal.inputs["Strength"].default_value
            mat.node_tree.links.remove(link)
    bpy.context.view_layer.update()
    span = max(max(obj.dimensions), 1e-6)
    distance = _adaptive_extrusion(obj, source, span) if extrusion is None else extrusion

    with ExitStack() as cages:
        cage = cages.enter_context(_bake_cage(obj, distance, use_cage))
        normals = _bake_cycles_map(obj, "NORMAL", resolution, source, extrusion=distance,
                                   max_ray_distance=max_ray_distance, cage=cage)
        score = _normal_quality(normals)
        retried = score[0] > MISS_RATIO_LIMIT and extrusion is None
        if retried:
            retry_distance = min(span * 0.5, distance * 2.5)
            retry_cage = cages.enter_context(_bake_cage(obj, retry_distance, use_cage))
            candidate = _bake_cycles_map(obj, "NORMAL", resolution, source, extrusion=retry_distance,
                                         max_ray_distance=max_ray_distance, cage=retry_cage)
            retry_score = _normal_quality(candidate)
            if retry_score < score:
                normals, candidate = candidate, normals
                distance, score, cage = retry_distance, retry_score, retry_cage
            _discard_maps(candidate)
        ao = _bake_cycles_map(obj, "AO", resolution, source, extrusion=distance,
                              max_ray_distance=max_ray_distance, cage=cage)
    quality = dict(errorPixelRatio=score[0], lowBlueRatio=score[1], extrusionUsed=distance,
                   retried=retried, usedCage=use_cage, marginPx=_bake_margin(resolution),
                   floatBuffer=all(node.image.is_float for node in normals.values()))
    for slot in obj.material_slots:
        mat = slot.material
        node = normals[mat]
        if slot.slot_index in details:
            _blend_baked_normal(node.image, *details[slot.slot_index])
        _pack_normal_png(node.image)
        if _find_principled_bsdf(mat) is None:
            continue
        tree = mat.node_tree
        normal = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(node.outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs["Normal"], _find_principled_bsdf(mat).inputs["Normal"])
    _finish_ao(ao, 1.0, pack_with_mr=True)
    return quality


def _protect_uv_seams(obj, modifier):
    """Weight COLLAPSE costs at UV island borders. Its delimit flags only affect DISSOLVE."""
    if not obj.data.uv_layers:
        return None
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        uv = bm.loops.layers.uv.active
        border = set()
        for edge in bm.edges:
            if edge.seam or not edge.is_manifold:
                border.update(v.index for v in edge.verts)
                continue
            a, b = edge.link_loops
            if b.vert != a.vert:
                b = b.link_loop_next
            # Compare both face corners at each end of the edge (mirrored islands included).
            other_a = a.link_loop_next
            other_b = b.link_loop_next if b.link_loop_next.vert == other_a.vert else b.link_loop_prev
            if a[uv].uv != b[uv].uv or other_a[uv].uv != other_b[uv].uv:
                border.update(v.index for v in edge.verts)
    finally:
        bm.free()
    if not border:
        return None
    group = obj.vertex_groups.new(name="AStudio UV borders")
    group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    group.add(list(border), 0.1, "REPLACE")
    modifier.vertex_group = group.name
    modifier.vertex_group_factor = 4.0
    return group.name


@contextmanager
def _lod_bake_sources(targets, *, sharp_angle=None):
    """Keep every master in the bake scene so contacts between parts use full geometry."""
    sources = {}
    visibility = {obj: obj.hide_render for obj in targets}
    try:
        for obj in targets:
            _prepare_materials(obj, needs_uv=True, sharp_angle=sharp_angle)
            high = obj.copy()
            high.data = obj.data.copy()
            bpy.context.collection.objects.link(high)
            sources[obj] = high
            for slot in high.material_slots:
                slot.material = slot.material.copy()
            obj.hide_render = True
        yield sources
    finally:
        for obj, hidden in visibility.items():
            obj.hide_render = hidden
        for high in sources.values():
            mesh = high.data
            materials = {slot.material for slot in high.material_slots}
            bpy.data.objects.remove(high, do_unlink=True)
            bpy.data.meshes.remove(mesh)
            for mat in materials:
                if mat and not mat.users:
                    bpy.data.materials.remove(mat)


def _weld_coincident_vertices_preserving_uvs(obj) -> int:
    """Weld split UV-island boundary vertices before Decimate so triangles cannot tear open."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        before = len(bm.verts)
        if before > 0:
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
            after = len(bm.verts)
            if after < before:
                bm.normal_update()
                bm.to_mesh(obj.data)
                obj.data.update()
                return before - after
        return 0
    finally:
        bm.free()


def _op_decimate(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    targets, _ = _resolve_target_meshes(params, mesh_objects)
    total_before_tris = sum(_mesh_triangle_count(obj.data) for obj in targets)

    raw_target_tris = params.get("targetTriangles")
    if raw_target_tris is None:
        raw_target_tris = params.get("target_triangles")
    if raw_target_tris is not None:
        target_tris = int(round(_validate_float(raw_target_tris, "targetTriangles", min_val=100.0, max_val=2_000_000.0)))
        if total_before_tris <= 0:
            raise RefineError("Cannot decimate empty meshes.")
        ratio = max(MIN_DECIMATE_RATIO, min(MAX_DECIMATE_RATIO, float(target_tris) / float(total_before_tris)))
    else:
        if "ratio" not in params or params["ratio"] is None:
            raise RefineError("Operation 'decimate' requires parameter 'ratio' in [0.01, 1.0] or 'targetTriangles'.")
        ratio = _validate_float(
            params["ratio"], "ratio", min_val=MIN_DECIMATE_RATIO, max_val=MAX_DECIMATE_RATIO
        )
        target_tris = int(round(total_before_tris * ratio))

    triangulate = _validate_bool(params.get("triangulate", False), "triangulate")
    preserve_uv = _validate_bool(params.get("preserveUv", True), "preserveUv")

    bake_maps = _validate_bool(params.get("bakeMaps", False), "bakeMaps")
    resolution = _validate_int(params.get("bakeResolution", 2048), "bakeResolution", 512, 4096)
    extrusion = params.get("cageExtrusion")
    if extrusion is not None:
        extrusion = _validate_float(extrusion, "cageExtrusion", 0.0, 1000.0)
    ray_distance = _validate_float(params.get("maxRayDistance", 0.0), "maxRayDistance", 0.0, 1000.0)
    use_cage = _validate_bool(params.get("useAutoCage", False), "useAutoCage")
    sharp_angle = _sharp_angle(params)

    for obj in targets:
        if len(obj.data.polygons) == 0:
            raise RefineError(f"Cannot decimate mesh '{obj.name}': mesh has no polygons.")
        if _has_shape_keys(obj.data):
            raise RefineError(
                f"Cannot decimate mesh '{obj.name}': Blender cannot apply Decimate "
                "modifiers to meshes with shape keys."
            )

    per_part: list[dict[str, Any]] = []
    skinned_touched = False
    with _lod_bake_sources(targets if bake_maps else [], sharp_angle=sharp_angle) as sources:
        for obj in targets:
            _ensure_unique_mesh_data(obj)
            before_tris = _mesh_triangle_count(obj.data)
            if any(m.type == "ARMATURE" for m in obj.modifiers):
                skinned_touched = True
            if ratio < 0.999:
                # Weld split vertices (e.g., Tripo UV-island seams) so Decimate stays watertight!
                _weld_coincident_vertices_preserving_uvs(obj)
                mod = obj.modifiers.new(name="AStudioDecimate", type="DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = ratio
                if hasattr(mod, "use_collapse_triangulate"):
                    mod.use_collapse_triangulate = triangulate
                protection = _protect_uv_seams(obj, mod) if preserve_uv else None
                try:
                    _apply_modifier_at_top(obj, mod)
                finally:
                    if protection and (group := obj.vertex_groups.get(protection)):
                        obj.vertex_groups.remove(group)
                obj.data.validate(clean_customdata=False)
            if sharp_angle is not None:
                _shade_by_angle(obj, sharp_angle)
            part = {"name": obj.name, "triangles_before": before_tris,
                    "triangles_after": _mesh_triangle_count(obj.data)}
            if bake_maps:
                obj.hide_render = False
                quality = _bake_lod_maps(obj, sources[obj], resolution, extrusion=extrusion,
                                         max_ray_distance=ray_distance, use_cage=use_cage)
                part["bakeQuality"] = quality
                if quality["errorPixelRatio"] > MISS_RATIO_LIMIT:
                    limitations.append(f"{obj.name}: {quality['errorPixelRatio']:.2%} of normal atlas "
                                       "pixels have blue < 0.05; inspect for projection misses.")
                obj.hide_render = True
            per_part.append(part)

    if skinned_touched:
        limitations.append(
            "Decimate applied before Armature modifier to preserve skinning & UVs; "
            "verify joint silhouette on aggressive LOD ratios."
        )

    result = {
        "targeted_parts": [obj.name for obj in targets],
        "ratio": round(ratio, 4),
        "targetTriangles": target_tris,
        "preserveUv": preserve_uv,
        "triangulate": triangulate,
        "bakeMaps": bake_maps,
        "bakeResolution": resolution if bake_maps else None,
        "per_part": per_part,
    }
    if bake_maps:
        # Report the worst part so a small damaged mesh cannot disappear in a scene average.
        worst = max(per_part, key=lambda part: (part["bakeQuality"]["errorPixelRatio"],
                                                part["bakeQuality"]["lowBlueRatio"]))
        result["bakeQuality"] = {**worst["bakeQuality"], "part": worst["name"]}
    return result


def _sharp_angle(params):
    angle = _get_param(params, ("sharpAngle", "autoSmoothAngle"))
    return None if angle is None else _validate_float(angle, "sharpAngle", 0.0, 180.0)


def _shade_by_angle(obj, degrees):
    mesh = obj.data
    if mesh.has_custom_normals:
        # Imported glTF corner normals override smooth groups until cleared.
        visibility = _select_only(obj)
        try:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        finally:
            _restore_visibility(obj, *visibility)
    for face in mesh.polygons:
        face.use_smooth = True
    mesh.set_sharp_from_angle(angle=math.radians(degrees))
    if hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True


def _op_smooth(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    del limitations
    targets, _ = _resolve_target_meshes(params, mesh_objects)
    levels = _validate_int(params.get("levels", 1), "levels", 1, 20)
    mode = params.get("mode", "geometry" if "levels" in params else "shading")
    if params.get("op") == "shade_smooth":
        mode = "shading"
    if mode not in ("geometry", "shading"):
        raise RefineError("Smooth mode must be 'geometry' or 'shading'.")
    sharp_angle = _sharp_angle(params)
    for obj in targets:
        if len(obj.data.polygons) == 0:
            raise RefineError(f"Cannot smooth mesh '{obj.name}': mesh has no polygons.")

    smoothed_parts: list[str] = []
    for obj in targets:
        _ensure_unique_mesh_data(obj)
        if mode == "geometry":
            mod = obj.modifiers.new("AStudioSmooth", "SMOOTH")
            mod.iterations = levels
            _apply_modifier_at_top(obj, mod)
        prev_vp, prev_sel = _select_only(obj)
        try:
            res = bpy.ops.object.shade_smooth()
            if "FINISHED" not in res:
                raise RefineError(
                    f"shade_smooth did not finish on '{obj.name}' (result={res})."
                )
        finally:
            _restore_visibility(obj, prev_vp, prev_sel)
        if sharp_angle is not None:
            _shade_by_angle(obj, sharp_angle)
        smoothed_parts.append(obj.name)

    return {
        "targeted_parts": smoothed_parts,
        "mode": mode,
        "iterations": levels if mode == "geometry" else 0,
    }


def _op_recalc_normals(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    inside = _validate_bool(params.get("inside", False), "inside")
    targets, _ = _resolve_target_meshes(params, mesh_objects)
    for obj in targets:
        if len(obj.data.polygons) == 0:
            raise RefineError(
                f"Cannot recalculate normals on '{obj.name}': mesh has no polygons."
            )

    _ensure_object_mode()
    used_edit_fallback = False
    for obj in targets:
        _ensure_unique_mesh_data(obj)
        mesh = obj.data
        if _has_shape_keys(mesh):
            used_edit_fallback = True
            prev_vp, prev_sel = _select_only(obj)
            try:
                bpy.ops.object.mode_set(mode="EDIT")
                bm = bmesh.from_edit_mesh(mesh)
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                if inside:
                    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
                bm.normal_update()
                bmesh.update_edit_mesh(mesh, loop_triangles=True, destructive=False)
            finally:
                _ensure_object_mode()
                _restore_visibility(obj, prev_vp, prev_sel)
        else:
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                if inside:
                    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
                bm.normal_update()
                bm.to_mesh(mesh)
            finally:
                bm.free()
            mesh.update()

    if used_edit_fallback:
        limitations.append(
            "Used edit-mode bmesh normal recalculation on mesh(es) with shape keys "
            "to preserve morph targets."
        )

    return {
        "targeted_parts": [obj.name for obj in targets],
        "inside": inside,
    }


def _op_merge_vertices(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    del limitations
    distance = _validate_float(
        _get_param(
            params,
            ("distance", "threshold", "merge_distance"),
            DEFAULT_MERGE_DISTANCE,
        ),
        "distance",
        min_val=MIN_MERGE_DISTANCE,
        max_val=MAX_MERGE_DISTANCE,
    )
    targets, _ = _resolve_target_meshes(params, mesh_objects)
    for obj in targets:
        if len(obj.data.vertices) == 0:
            raise RefineError(
                f"Cannot merge vertices on '{obj.name}': mesh has no vertices."
            )
        if _has_shape_keys(obj.data):
            raise RefineError(
                f"Cannot merge vertices on '{obj.name}': mesh has shape keys "
                "which would be lost by bmesh topology merge."
            )

    _ensure_object_mode()
    total_merged = 0
    per_part: list[dict[str, Any]] = []
    for obj in targets:
        _ensure_unique_mesh_data(obj)
        mesh = obj.data
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            verts_before = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=distance)
            verts_after = len(bm.verts)
            bm.normal_update()
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
        merged = verts_before - verts_after
        total_merged += merged
        per_part.append({
            "name": obj.name,
            "vertices_before": verts_before,
            "vertices_after": verts_after,
            "merged_vertices": merged,
        })

    return {
        "targeted_parts": [obj.name for obj in targets],
        "distance": distance,
        "total_merged_vertices": total_merged,
        "per_part": per_part,
    }


def _op_smart_uv(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    angle_deg_param = params.get("angle_limit_deg")
    angle_param = params.get("angle_limit")
    if angle_deg_param is not None and angle_param is not None:
        raise RefineError("Specify either 'angle_limit_deg' or 'angle_limit', not both.")

    if angle_deg_param is not None:
        angle_deg = _validate_float(
            angle_deg_param,
            "angle_limit_deg",
            min_val=MIN_SMART_UV_ANGLE_DEG,
            max_val=MAX_SMART_UV_ANGLE_DEG,
        )
        angle_rad = math.radians(angle_deg)
    elif angle_param is not None:
        raw_angle = _validate_float(
            angle_param, "angle_limit", min_val=0.01, max_val=MAX_SMART_UV_ANGLE_DEG
        )
        if raw_angle <= math.radians(MAX_SMART_UV_ANGLE_DEG) + 1e-6:
            angle_rad = max(math.radians(MIN_SMART_UV_ANGLE_DEG), raw_angle)
            angle_deg = math.degrees(angle_rad)
        else:
            angle_deg = _validate_float(
                raw_angle,
                "angle_limit",
                min_val=MIN_SMART_UV_ANGLE_DEG,
                max_val=MAX_SMART_UV_ANGLE_DEG,
            )
            angle_rad = math.radians(angle_deg)
    else:
        angle_deg = DEFAULT_SMART_UV_ANGLE_DEG
        angle_rad = math.radians(angle_deg)

    island_margin = _validate_float(
        params.get("island_margin", DEFAULT_SMART_UV_MARGIN),
        "island_margin",
        min_val=0.0,
        max_val=MAX_SMART_UV_MARGIN,
    )
    correct_aspect = _validate_bool(
        params.get("correct_aspect", True), "correct_aspect"
    )
    scale_to_bounds = _validate_bool(
        params.get("scale_to_bounds", False), "scale_to_bounds"
    )
    seams_from_sharp = _validate_bool(params.get("seamsFromSharp", True), "seamsFromSharp")
    average_scale = _validate_bool(params.get("averageScale", True), "averageScale")
    sharp_angle = _sharp_angle(params)

    targets, _ = _resolve_target_meshes(params, mesh_objects)
    for obj in targets:
        if len(obj.data.polygons) == 0:
            raise RefineError(
                f"Cannot run smart_uv on '{obj.name}': mesh has no polygons."
            )

    op_kwargs = _filter_op_kwargs(
        bpy.ops.uv.smart_project,
        {
            "angle_limit": angle_rad,
            "island_margin": island_margin,
            "correct_aspect": correct_aspect,
            "scale_to_bounds": scale_to_bounds,
        },
    )

    had_existing_uvs = False
    processed: list[dict[str, Any]] = []
    for obj in targets:
        _ensure_unique_mesh_data(obj)
        mesh = obj.data
        if sharp_angle is not None:
            mesh.set_sharp_from_angle(angle=math.radians(sharp_angle))
        if seams_from_sharp:
            for edge in mesh.edges:
                if edge.use_edge_sharp:
                    edge.use_seam = True
        if len(mesh.uv_layers) > 0:
            had_existing_uvs = True
        else:
            mesh.uv_layers.new(name="UVMap")
        if mesh.uv_layers.active is None:
            mesh.uv_layers.active = mesh.uv_layers[0]

        prev_vp, prev_sel = _select_only(obj)
        try:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_mode(type="FACE")
            bpy.ops.mesh.select_all(action="SELECT")
            res = bpy.ops.uv.smart_project(**op_kwargs)
            if "FINISHED" not in res:
                raise RefineError(
                    f"smart_project did not finish on '{obj.name}' (result={res})."
                )
            if average_scale:
                bpy.ops.uv.average_islands_scale()
                # Averaging changes island extents. Pack again to restore atlas padding.
                bpy.ops.uv.pack_islands(margin=island_margin, margin_method="FRACTION",
                                        shape_method="AABB", rotate_method="CARDINAL")
        finally:
            _ensure_object_mode()
            _restore_visibility(obj, prev_vp, prev_sel)

        processed.append({
            "name": obj.name,
            "active_uv_layer": mesh.uv_layers.active.name if mesh.uv_layers.active else None,
        })

    if had_existing_uvs:
        limitations.append(
            "Smart UV projection overwrote the active UV layout on targeted mesh(es); "
            "existing image textures baked to prior UVs may no longer align."
        )

    return {
        "targeted_parts": [obj.name for obj in targets],
        "angle_limit_deg": angle_deg,
        "island_margin": island_margin,
        "averageScale": average_scale,
        "seamsFromSharp": seams_from_sharp,
        "per_part": processed,
    }


def _op_subdivide(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    levels = _validate_int(
        _get_param(params, ("levels", "level"), MIN_SUBDIV_LEVEL),
        "levels",
        min_val=MIN_SUBDIV_LEVEL,
        max_val=MAX_SUBDIV_LEVEL,
    )
    subdiv_type = _validate_nonempty_str(
        params.get("subdivision_type", "CATMULL_CLARK"), "subdivision_type"
    ).upper()
    if subdiv_type not in ("CATMULL_CLARK", "SIMPLE"):
        raise RefineError(
            f"Invalid subdivision_type '{subdiv_type}'. Expected 'CATMULL_CLARK' or 'SIMPLE'."
        )

    targets, _ = _resolve_target_meshes(params, mesh_objects)

    total_input_tris = 0
    total_input_verts = 0
    for obj in targets:
        mesh = obj.data
        if len(mesh.polygons) == 0:
            raise RefineError(
                f"Cannot subdivide mesh '{obj.name}': mesh has no polygons."
            )
        if _has_shape_keys(mesh):
            raise RefineError(
                f"Cannot subdivide mesh '{obj.name}': Blender cannot apply Subsurf "
                "modifiers to meshes with shape keys."
            )
        total_input_tris += _mesh_triangle_count(mesh)
        total_input_verts += len(mesh.vertices)

    estimated_tris = total_input_tris * (4 ** levels)
    if (
        total_input_tris > MAX_SUBDIV_INPUT_TRIS
        or total_input_verts > MAX_SUBDIV_INPUT_VERTS
        or estimated_tris > MAX_SUBDIV_ESTIMATED_TRIS
    ):
        raise RefineError(
            f"Asset too large for subdivision (level {levels}): "
            f"input_tris={total_input_tris}, input_verts={total_input_verts}, "
            f"estimated_output_tris={estimated_tris} exceeds limits "
            f"(max_input_tris={MAX_SUBDIV_INPUT_TRIS}, "
            f"max_output_tris={MAX_SUBDIV_ESTIMATED_TRIS})."
        )

    per_part: list[dict[str, Any]] = []
    skinned_touched = False
    for obj in targets:
        _ensure_unique_mesh_data(obj)
        before_tris = _mesh_triangle_count(obj.data)
        if any(m.type == "ARMATURE" for m in obj.modifiers):
            skinned_touched = True
        mod = obj.modifiers.new(name="AStudioSubsurf", type="SUBSURF")
        mod.subdivision_type = subdiv_type
        mod.levels = levels
        mod.render_levels = levels
        _apply_modifier_at_top(obj, mod)
        after_tris = _mesh_triangle_count(obj.data)
        per_part.append({
            "name": obj.name,
            "triangles_before": before_tris,
            "triangles_after": after_tris,
        })

    if skinned_touched:
        limitations.append(
            "Subdivision applied before Armature modifier to preserve skinning; "
            "vertex weights were interpolated onto subdivided vertices."
        )

    return {
        "targeted_parts": [obj.name for obj in targets],
        "levels": levels,
        "subdivision_type": subdiv_type,
        "estimated_triangles": estimated_tris,
        "per_part": per_part,
    }


def _apply_color_to_material(
    mat: Any,
    lin_r: float,
    lin_g: float,
    lin_b: float,
    explicit_alpha: Optional[float],
) -> bool:
    node_tree = _ensure_material_nodes(mat)
    bsdf = _find_principled_bsdf(mat)
    if bsdf is None:
        bsdf = node_tree.nodes.new(type="ShaderNodeBsdfPrincipled")
        output_node = None
        for node in node_tree.nodes:
            if node.type == "OUTPUT_MATERIAL":
                output_node = node
                break
        if output_node is None:
            output_node = node_tree.nodes.new(type="ShaderNodeOutputMaterial")
        node_tree.links.new(bsdf.outputs["BSDF"], output_node.inputs["Surface"])

    bc_input = bsdf.inputs.get("Base Color")
    if bc_input is None:
        raise RefineError(
            f"Principled BSDF on material '{mat.name}' has no 'Base Color' input."
        )

    unlinked_texture = False
    if bc_input.is_linked:
        for link in list(bc_input.links):
            node_tree.links.remove(link)
        unlinked_texture = True

    existing_alpha = float(bc_input.default_value[3])
    final_alpha = explicit_alpha if explicit_alpha is not None else existing_alpha
    bc_input.default_value = (lin_r, lin_g, lin_b, final_alpha)
    mat.diffuse_color = (lin_r, lin_g, lin_b, final_alpha)

    if explicit_alpha is not None:
        alpha_input = bsdf.inputs.get("Alpha")
        if alpha_input is not None:
            if alpha_input.is_linked:
                for link in list(alpha_input.links):
                    node_tree.links.remove(link)
            alpha_input.default_value = explicit_alpha

    return unlinked_texture


def _op_material_color(
    params: dict[str, Any],
    mesh_objects: list[Any],
    limitations: list[str],
) -> dict[str, Any]:
    raw_color = _get_param(params, ("color", "hex", "hex_color"))
    if raw_color is None:
        raise RefineError(
            "Operation 'material_color' requires parameter 'color' (or 'hex')."
        )
    lin_r, lin_g, lin_b, explicit_alpha = _parse_hex_to_linear_rgba(raw_color)

    slot_index_raw = _get_param(params, ("slot_index", "slot", "material_slot"))
    slot_index: Optional[int] = (
        _validate_int(slot_index_raw, "slot_index", min_val=0)
        if slot_index_raw is not None
        else None
    )
    mat_name_raw = _get_param(params, ("material_name", "material"))
    material_name: Optional[str] = (
        _validate_nonempty_str(mat_name_raw, "material_name")
        if mat_name_raw is not None
        else None
    )

    targets, _ = _resolve_target_meshes(params, mesh_objects)

    # Build explicit (obj, slot_idx) worklist before mutating anything.
    work_items: list[tuple[Any, Optional[int]]] = []
    for obj in targets:
        slots = obj.material_slots
        if slot_index is not None:
            if slot_index >= len(slots):
                raise RefineError(
                    f"Invalid slot_index {slot_index} for mesh '{obj.name}' "
                    f"(has {len(slots)} material slot(s))."
                )
            if material_name is not None:
                slot_mat = slots[slot_index].material
                if slot_mat is None or slot_mat.name != material_name:
                    raise RefineError(
                        f"Mesh '{obj.name}' slot {slot_index} does not use "
                        f"material '{material_name}'."
                    )
            work_items.append((obj, slot_index))
        elif material_name is not None:
            for idx, slot in enumerate(slots):
                if slot.material is not None and slot.material.name == material_name:
                    work_items.append((obj, idx))
        else:
            if len(slots) == 0:
                work_items.append((obj, None))
            else:
                for idx in range(len(slots)):
                    work_items.append((obj, idx))

    if not work_items:
        if material_name is not None:
            raise RefineError(
                f"Material '{material_name}' was not found on targeted mesh(es)."
            )
        raise RefineError("No material slots matched the requested selection.")

    # Isolate multi-user mesh datablocks before editing per-slot materials.
    touched_objs: set[str] = set()
    for obj, _ in work_items:
        if obj.name not in touched_objs:
            _ensure_unique_mesh_data(obj)
            touched_objs.add(obj.name)

    updated_slots: list[dict[str, Any]] = []
    any_unlinked_texture = False
    for obj, idx in work_items:
        if idx is None:
            new_mat = bpy.data.materials.new(name=f"{obj.name}_color")
            obj.data.materials.append(new_mat)
            actual_idx = len(obj.material_slots) - 1
            orig_name = None
            target_mat = new_mat
        else:
            slot = obj.material_slots[idx]
            actual_idx = idx
            if slot.material is None:
                new_mat = bpy.data.materials.new(name=f"{obj.name}_slot{idx}_color")
                slot.material = new_mat
                orig_name = None
                target_mat = new_mat
            else:
                orig_name = slot.material.name
                # Always duplicate first to protect unselected objects and slots.
                mat_copy = slot.material.copy()
                mat_copy.name = f"{orig_name}_color"
                slot.material = mat_copy
                target_mat = mat_copy

        unlinked = _apply_color_to_material(
            target_mat, lin_r, lin_g, lin_b, explicit_alpha
        )
        if unlinked:
            any_unlinked_texture = True
        updated_slots.append({
            "object": obj.name,
            "slot_index": actual_idx,
            "original_material": orig_name,
            "assigned_material": target_mat.name,
            "unlinked_base_color_texture": unlinked,
        })

    if any_unlinked_texture:
        limitations.append(
            "Detached existing Base Color texture link(s) on duplicated material(s) "
            "so the flat linear color exports cleanly to GLB."
        )

    return {
        "targeted_parts": sorted(touched_objs),
        "color_hex": str(raw_color).strip(),
        "color_linear_rgba": [
            lin_r,
            lin_g,
            lin_b,
            explicit_alpha if explicit_alpha is not None else 1.0,
        ],
        "updated_slots": updated_slots,
    }


def _check_unselected_unchanged(
    before_snapshot: dict[str, Any],
    after_snapshot: dict[str, Any],
    targeted_names: set[str],
) -> None:
    before_by_name = {p["name"]: p for p in before_snapshot["parts"]}
    after_by_name = {p["name"]: p for p in after_snapshot["parts"]}
    for name, before_part in before_by_name.items():
        if name in targeted_names:
            continue
        if name not in after_by_name:
            raise RefineError(
                f"Consistency check failed: unselected mesh '{name}' is missing after op."
            )
        after_part = after_by_name[name]
        for field in ("vertices", "polygons", "triangles"):
            if before_part[field] != after_part[field]:
                raise RefineError(
                    f"Consistency check failed: unselected mesh '{name}' changed "
                    f"{field} ({before_part[field]} -> {after_part[field]})."
                )
        before_mats = [s["name"] for s in before_part["materials"]]
        after_mats = [s["name"] for s in after_part["materials"]]
        if before_mats != after_mats:
            raise RefineError(
                f"Consistency check failed: unselected mesh '{name}' changed "
                f"materials ({before_mats} -> {after_mats})."
            )


def _verify_glb_binary(glb_path: str, expected_mesh_count: int, required_maps: dict) -> dict[str, Any]:
    if not os.path.isfile(glb_path):
        raise RefineError(f"Exported GLB file not found: {glb_path}")
    file_size = os.path.getsize(glb_path)
    if file_size < 20:
        raise RefineError(f"Exported GLB is truncated ({file_size} bytes).")

    with open(glb_path, "rb") as fh:
        header = fh.read(12)
        magic, version, declared_length = struct.unpack("<4sII", header)
        if magic != b"glTF":
            raise RefineError(f"Invalid GLB magic header: {magic!r}.")
        if version != 2:
            raise RefineError(f"Unsupported GLB version: {version}.")
        if declared_length != file_size:
            raise RefineError(
                f"GLB header length mismatch: declared={declared_length}, actual={file_size}."
            )
        chunk_header = fh.read(8)
        if len(chunk_header) != 8:
            raise RefineError("GLB missing initial JSON chunk header.")
        chunk_len, chunk_type = struct.unpack("<I4s", chunk_header)
        if chunk_type != b"JSON":
            raise RefineError(f"GLB first chunk is not JSON (got {chunk_type!r}).")
        json_bytes = fh.read(chunk_len)
        if len(json_bytes) != chunk_len:
            raise RefineError("GLB JSON chunk is truncated.")

    try:
        doc = json.loads(json_bytes.decode("utf-8"))
    except Exception as exc:
        raise RefineError(f"GLB JSON chunk is invalid UTF-8/JSON: {exc}") from exc

    asset_version = str(doc.get("asset", {}).get("version", ""))
    if not asset_version.startswith("2."):
        raise RefineError(f"Unexpected glTF asset version: '{asset_version}'.")

    glb_meshes = doc.get("meshes", [])
    if expected_mesh_count > 0 and len(glb_meshes) == 0:
        raise RefineError("Exported GLB contains 0 meshes despite non-empty scene.")

    exported_materials = {mat.get("name"): mat for mat in doc.get("materials", [])}
    for name, keys in required_maps.items():
        for key in keys:
            if key not in exported_materials.get(name, {}):
                raise RefineError(f"Exported material '{name}' is missing its baked {key}.")

    return {
        "bytes": file_size,
        "glb_version": version,
        "asset_version": asset_version,
        "mesh_count": len(glb_meshes),
        "node_count": len(doc.get("nodes", [])),
        "material_count": len(doc.get("materials", [])),
        "skin_count": len(doc.get("skins", [])),
        "animation_count": len(doc.get("animations", [])),
    }


def _safe_solver_triangles(mesh):
    """Extract triangles for Quadriflow without letting quad diagonals collide into non-manifold edges."""
    mesh.calc_loop_triangles()
    xyz = np.empty(len(mesh.vertices) * 3, np.float32)
    triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.vertices.foreach_get('co', xyz)
    mesh.loop_triangles.foreach_get('vertices', triangles)
    tris = triangles.reshape(-1, 3)
    if len(tris) and any(p.loop_total != 3 for p in mesh.polygons):
        edges = np.stack((tris, np.roll(tris, -1, axis=1)), axis=-1).reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        if np.any(counts > 2):
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                quads = [f for f in bm.faces if len(f.verts) == 4]
                for f in quads:
                    if not f.is_valid or len(f.verts) != 4:
                        continue
                    v0, v1, v2, v3 = f.verts
                    if bm.edges.get((v0, v2)) is None:
                        bmesh.utils.face_split(f, v0, v2)
                    elif bm.edges.get((v1, v3)) is None:
                        bmesh.utils.face_split(f, v1, v3)
                    else:
                        bmesh.ops.poke(bm, faces=[f])
                ngons = [f for f in bm.faces if len(f.verts) > 3]
                if ngons:
                    bmesh.ops.triangulate(bm, faces=ngons)
                bm.verts.index_update()
                xyz = np.asarray([v.co[:] for v in bm.verts], dtype=np.float32).reshape(-1)
                triangles = np.asarray([[v.index for v in f.verts] for f in bm.faces if len(f.verts) == 3], dtype=np.int32).reshape(-1)
            finally:
                bm.free()
    return xyz, triangles


def _solve_quad_field(obj, target, symmetry, sharp, voxel, cache=None):
    """Bound each native solver invocation and retain the conditioned surface for retry."""
    mesh = obj.data
    xyz, triangles = _safe_solver_triangles(mesh)
    # Only these arrays and the three solver options enter the child process.
    # Instance transforms, weights, materials and UVs remain object-local.
    import hashlib
    signature = hashlib.sha256(xyz)
    signature.update(triangles)
    geometry = (xyz.size, triangles.size, signature.digest())
    script = os.path.join(os.path.dirname(__file__), "blender_quad_solver.py")
    with ExitStack() as stack:
        paths = []
        for _ in range(2):
            fd, path = tempfile.mkstemp(suffix=".npz")
            os.close(fd)
            stack.callback(os.unlink, path)
            paths.append(path)
        np.savez(paths[0], xyz=xyz.reshape(-1,3), triangles=triangles.reshape(-1,3))
        levels = [0]
        if voxel and target >= 500:
            levels.append(1)
        if voxel and target >= 2000:
            levels.append(2)
        for level in levels:
            count = max(8, round(target / 4**level))
            key = (geometry, count, symmetry, sharp)
            solution = cache.get(key) if cache is not None else None
            if solution is None:
                cmd = [bpy.app.binary_path, '-b', '-t', '4', '--factory-startup', '--python-exit-code', '1',
                       '-P', script, '--', *paths, str(count), str(int(symmetry)), str(int(sharp))]
                # A failed previous level may have written a partial file.
                with open(paths[1], 'wb'):
                    pass
                try:
                    proc = subprocess.run(cmd, capture_output=True, timeout=max(120., min(240., count/100)))
                except subprocess.TimeoutExpired:
                    print(f"Quadriflow exceeded solve time at {count} faces on {obj.name}", flush=True)
                    continue
                if proc.returncode or not os.path.getsize(paths[1]):
                    continue
                with np.load(paths[1], allow_pickle=False) as solved:
                    solution = (solved["xyz"], solved["quads"])
                if cache is not None:
                    cache[key] = solution
            low = bpy.data.meshes.new(mesh.name + "_Quad")
            low.from_pydata(solution[0].tolist(), [], solution[1].tolist())
            obj.data = low
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
            if level:
                subdivision = obj.modifiers.new("Refine coarse quad field", 'SUBSURF')
                subdivision.levels = level
                _apply_modifier_at_top(obj, subdivision)
            bpy.ops.object.shade_smooth()
            return True
    return False


def _quad_remesh(obj, high, target, symmetry, sharp, cache=None):
    _select_only(obj)
    if obj.data.shape_keys:
        raise RefineError(f"{obj.name} has morph targets that cannot survive a topology change")
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        span = float(np.ptp(np.asarray([v.co[:] for v in bm.verts]), axis=0).max())
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=span*1e-5)
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context='EDGES')
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        # Tiny closed handles in scanned clothing can stall integer field optimization.
        perforated = (len(bm.verts) - len(bm.edges) + len(bm.faces) < -24
                      and all(e.is_manifold for e in bm.edges))
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    # Quadriflow's manifold preflight treats edges below a fixed local-space epsilon
    # as zero length. Condition the working copy for miniature and metre-scale assets.
    unit_scale = 1000. / max(span, 1e-9)
    obj.data.use_mirror_x = symmetry
    obj.data.use_mirror_y = obj.data.use_mirror_z = False
    for voxel in ((True,) if perforated else (False, True)):
        if voxel:
            if not perforated:
                from blender_extremity_repair import pair_closed_source
                if _mesh_triangle_count(high.data) <= 2.1*target and pair_closed_source(obj, high, target):
                    return False
                # A failed native solve may already have decimated the input.
                # Rasterize the untouched source when retrying at voxel resolution.
                previous = obj.data
                obj.data = high.data.copy()
                if not previous.users:
                    bpy.data.meshes.remove(previous)
            coords = np.array([v.co[:] for v in obj.data.vertices])
            extents = np.ptp(coords, axis=0)
            # Bound the enclosing grid for bulky assets while allowing finer
            # fingers on narrow figures. OpenVDB allocates its band sparsely.
            obj.data.remesh_voxel_size = max(float(extents.max()) / 380,
                                             float(np.cbrt(extents.prod() / 32_000_000)))
            result = bpy.ops.object.voxel_remesh()
            if 'FINISHED' not in result:
                raise RefineError(f"Voxel remesh failed on {obj.name}: {result}")
            # OpenVDB can leave touching voxel shells sharing a single edge or vertex.
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            defects = [v for v in bm.verts if not v.is_manifold]
            if defects:
                bmesh.ops.delete(bm, geom=defects, context='VERTS')
                borders = [e for e in bm.edges if e.is_boundary]
                bmesh.ops.holes_fill(bm, edges=borders, sides=0)
                bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
            print(f"Voxel surface: {len(bm.faces)} faces, {len(defects)} contacts repaired", flush=True)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(obj.data)
            bm.free()
            bpy.ops.object.shade_smooth()
            relax = obj.modifiers.new("Relax voxel stair steps", 'SMOOTH')
            relax.iterations = 1
            _apply_modifier_at_top(obj, relax)
            projection = obj.modifiers.new("Recover pre-solve surface", 'SHRINKWRAP')
            projection.target = high
            projection.wrap_method = 'NEAREST_SURFACEPOINT'
            _apply_modifier_at_top(obj, projection)
        triangles = _mesh_triangle_count(obj.data)
        if triangles > target * 3:
            simplify = obj.modifiers.new("Condition field solver input", 'DECIMATE')
            simplify.ratio = min(1., max(1000, target * (1.47 if voxel else 1.07)) / triangles)
            _apply_modifier_at_top(obj, simplify)
        obj.data.transform(Matrix.Scale(unit_scale, 4))
        solved = _solve_quad_field(obj, target, symmetry, sharp and not voxel, voxel, cache)
        obj.data.transform(Matrix.Scale(1. / unit_scale, 4))
        if solved:
            return voxel
    raise QuadSolveError(f"Quadriflow could not reconstruct {obj.name} after voxel repair")


def _balance_quad_density(obj, budget):
    """Split complete strips of opposite quad edges when Quadriflow undershoots.

    Every touched face receives two opposite splits or four splits. This avoids
    T-junctions, isolated triangle fans and a second unbounded field solve.
    """
    if len(obj.data.polygons) >= .97*budget:
        return False
    if any(p.loop_total != 4 for p in obj.data.polygons):
        return False
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        strips = []
        remaining = set(bm.edges)
        while remaining:
            edge = remaining.pop()
            group, stack = [edge], [edge]
            while stack:
                current = stack.pop()
                for loop in current.link_loops:
                    opposite = loop.link_loop_next.link_loop_next.edge
                    if opposite in remaining:
                        remaining.remove(opposite)
                        group.append(opposite)
                        stack.append(opposite)
            strips.append(group)
        # Bisect the longest local edges first to improve the aspect ratio.
        strips.sort(key=lambda edges: sum(e.calc_length() for e in edges)/len(edges), reverse=True)
        selected, touched = [], set()
        gap = budget - len(bm.faces)
        for strip in strips:
            faces = {f for e in strip for f in e.link_faces}
            count = sum(len(e.link_faces) for e in strip)//2
            extra = count + (count-len(faces)) + len(faces & touched)
            if extra <= gap:
                selected.extend(strip)
                touched.update(faces)
                gap -= extra
            if gap < max(3,budget*.005):
                break
        if not selected:
            return False
        bmesh.ops.subdivide_edges(bm, edges=selected, cuts=1, use_grid_fill=True,
                                 use_only_quads=True, quad_corner_type='STRAIGHT_CUT')
        if any(len(f.verts)!=4 for f in bm.faces):
            return False
        bm.to_mesh(obj.data)
        return True
    finally:
        bm.free()


def _smart_quad_uv(
    obj,
    resolution: int = 2048,
    crease_deg: float = 43.0,
    limitations: list[str] | None = None,
):
    """Unwrap a retopologised mesh with every hard edge marked as a UV seam and resolution-scaled concave packing."""
    _select_only(obj)
    for layer in list(obj.data.uv_layers):
        obj.data.uv_layers.remove(layer)
    obj.data.uv_layers.new(name="SmartUV")

    # Prefer the shared seam-based UV unwrapper (marks hard edges as seams, cuts non-disk shells, straightens & packs)
    scripts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core_daemon", "scripts")
    if os.path.isdir(scripts_dir) and scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        import studio_uv
        studio_uv.unwrap_objects(
            [obj],
            crease_deg=crease_deg,
            atlas_size=int(resolution),
            rotate_method="CARDINAL",
            shape_method="CONCAVE",
        )
        mesh = obj.data
        mesh.calc_loop_triangles()
        uv = np.empty((len(mesh.loops), 2), np.float32)
        mesh.uv_layers.active.uv.foreach_get('vector', uv.ravel())
        indices = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get('loops', indices.ravel())
        a, b, c = uv[indices].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        auv = 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
        if auv.sum() > 0.04 and not (auv <= 1e-12).any():
            return
    except Exception as exc:
        msg = f"{obj.name}: seam unwrap failed ({exc}); used smart projection"
        print(msg, file=sys.stderr)
        if limitations is not None:
            limitations.append(msg)

    # Fallback: mark sharp edges as seams + smart_project at crease angle + concave pack
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.normal_update()
        crease_rad = math.radians(crease_deg)
        for edge in bm.edges:
            edge.seam = (not edge.is_manifold) or (not edge.smooth) or (edge.calc_face_angle(0.0) >= crease_rad)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()

    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        base_margin = max(2.0, 4.0 * (float(resolution) / 2048.0)) / float(max(256, resolution))
        for margin in (base_margin, 0.004, 0.001):
            bpy.ops.uv.smart_project(angle_limit=math.radians(crease_deg), island_margin=margin, correct_aspect=True)
            bpy.ops.uv.average_islands_scale()
            bpy.ops.uv.pack_islands(**_filter_op_kwargs(
                bpy.ops.uv.pack_islands,
                {"margin": margin, "margin_method": "ADD", "shape_method": "CONCAVE", "rotate_method": "CARDINAL"},
            ))
            bpy.ops.object.mode_set(mode='OBJECT')
            mesh = obj.data
            mesh.calc_loop_triangles()
            uv = np.empty((len(mesh.loops), 2), np.float32)
            mesh.uv_layers.active.uv.foreach_get('vector', uv.ravel())
            indices = np.empty((len(mesh.loop_triangles), 3), np.int32)
            mesh.loop_triangles.foreach_get('loops', indices.ravel())
            a, b, c = uv[indices].transpose(1, 0, 2)
            ab, ac = b - a, c - a
            if np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() > .04:
                break
            bpy.ops.object.mode_set(mode='EDIT')
        else:
            raise RefineError(f"UV packing left insufficient bake coverage on {obj.name}")
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')


def _transfer_skin(obj, high):
    if not high.vertex_groups:
        return 0
    obj.vertex_groups.clear()
    for group in high.vertex_groups:
        obj.vertex_groups.new(name=group.name)
    mod = obj.modifiers.new("Rest surface weights", 'DATA_TRANSFER')
    mod.object = high
    mod.use_vert_data = True
    mod.data_types_verts = {'VGROUP_WEIGHTS'}
    mod.vert_mapping = 'POLYINTERP_NEAREST'
    mod.layers_vgroup_select_src = 'ALL'
    mod.layers_vgroup_select_dst = 'NAME'
    _apply_modifier_at_top(obj, mod)
    _select_only(obj)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)
    rig = obj.find_armature()
    if rig:
        deform = {g.index for g in obj.vertex_groups if (b := rig.data.bones.get(g.name)) and b.use_deform}
        missing = sum(not any(g.group in deform and g.weight > 0 for g in v.groups) for v in obj.data.vertices)
        if missing:
            raise RefineError(f"{obj.name} has {missing} vertices without deform weights after transfer")
    return len(obj.vertex_groups)


def _retain_source_materials(obj, high):
    """Keep authored texture sampling when the caller opts out of rebaking."""
    source = BVHTree.FromObject(high, bpy.context.evaluated_depsgraph_get())
    obj.data.materials.clear()
    for slot in high.material_slots:
        obj.data.materials.append(slot.material)
    if len(high.material_slots) > 1:
        for face in obj.data.polygons:
            idx = source.find_nearest(face.center)[2]
            face.material_index = high.data.polygons[idx].material_index
    if not high.data.uv_layers:
        return
    # Keep the new atlas available to artists. The retained materials still require
    # their original UV domains, including glTF materials with two texture sets.
    obj.data.uv_layers.active.name = "Retopo Smart UV"
    for layer in high.data.uv_layers:
        obj.data.uv_layers.new(name=layer.name)
    mod = obj.modifiers.new("Original texture coordinates", 'DATA_TRANSFER')
    mod.object = high
    mod.use_loop_data = True
    mod.data_types_loops = {'UV'}
    mod.loop_mapping = 'POLYINTERP_NEAREST'
    mod.layers_uv_select_src = 'ALL'
    mod.layers_uv_select_dst = 'NAME'
    _apply_modifier_at_top(obj, mod)
    active = next(layer.name for layer in high.data.uv_layers if layer.active_render)
    obj.data.uv_layers[active].active_render = True
    obj.data.uv_layers.active = obj.data.uv_layers[active]


def _store_polygon_boundaries(mesh):
    # A face-local coordinate chart survives glTF triangle tessellation and UV seam splits.
    # glTF imports custom attributes per vertex. After retopology a point
    # can be shared by many corners and no longer has a unique chart value.
    attr = mesh.attributes.get("_AS_FACE")
    if attr is not None and (attr.domain != 'CORNER' or attr.data_type != 'FLOAT_VECTOR'):
        mesh.attributes.remove(attr)
        attr = None
    if attr is None:
        attr = mesh.attributes.new("_AS_FACE", 'FLOAT_VECTOR', 'CORNER')
    corners = np.zeros((len(mesh.loops), 3), dtype=np.float32)
    quad = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    tri = [(0, 0, 1), (1, 0, 1), (0, 1, 1)]
    for p in mesh.polygons:
        corners[p.loop_start:p.loop_start + p.loop_total] = quad if p.loop_total == 4 else tri
    attr.data.foreach_set('vector', corners.ravel())


@contextmanager
def _project_channel(materials, channel, emission_scale):
    """Redirect only the active surface output and restore even on bake failure."""
    with ExitStack() as stack:
        for mat in materials:
            tree = mat.node_tree
            bsdf = _find_principled_bsdf(mat)
            if not bsdf:
                raise RefineError(f"Cannot project {mat.name} without a Principled BSDF")
            output = tree.get_output_node('CYCLES')
            surface = output.inputs['Surface']
            previous = surface.links[0].from_socket if surface.links else None
            if previous:
                stack.callback(tree.links.new, previous, surface)
            emit = tree.nodes.new('ShaderNodeEmission')
            stack.callback(tree.nodes.remove, emit)
            tree.links.new(emit.outputs[0], surface)

            def connect(src, dst):
                if src.is_linked:
                    tree.links.new(src.links[0].from_socket, dst)
                else:
                    dst.default_value = src.default_value

            if channel == 'ProjectionCoverage':
                emit.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
            elif channel == 'MetallicRoughness':
                combine = tree.nodes.new('ShaderNodeCombineColor')
                stack.callback(tree.nodes.remove, combine)
                combine.inputs[0].default_value = 1
                connect(bsdf.inputs['Roughness'], combine.inputs[1])
                connect(bsdf.inputs['Metallic'], combine.inputs[2])
                tree.links.new(combine.outputs[0], emit.inputs[0])
            else:
                connect(bsdf.inputs['Base Color' if channel == 'BaseColor' else 'Emission Color'], emit.inputs[0])
                if channel == 'Emissive':
                    multiply = tree.nodes.new('ShaderNodeMath')
                    stack.callback(tree.nodes.remove, multiply)
                    multiply.operation = 'MULTIPLY'
                    connect(bsdf.inputs['Emission Strength'], multiply.inputs[0])
                    multiply.inputs[1].default_value = 1 / emission_scale
                    tree.links.new(multiply.outputs[0], emit.inputs[1])
        yield


@contextmanager
def _quad_projection_cage(obj, high, maximum):
    """Build a whole-body per-vertex BVH cage to prevent cross-limb/finger/lip ray piercing."""
    facial = obj.data.attributes.get("Face projection")
    tight = np.array([v.value > .5 for v in facial.data]) if facial is not None else None
    tree = BVHTree.FromPolygons([high.matrix_world @ v.co for v in high.data.vertices],
                                [p.vertices[:] for p in high.data.polygons])
    matrix = obj.matrix_world
    mesh = obj.data.copy()
    cage = bpy.data.objects.new(obj.name + "_Projection", mesh)
    try:
        bpy.context.collection.objects.link(cage)
        mesh.transform(matrix)
        for face in mesh.polygons:
            face.use_smooth = True
        for edge in mesh.edges:
            edge.use_edge_sharp = False
        mesh.update()
        span = max(max(obj.dimensions), 1e-6)
        bias = span * .0008
        nearest = [tree.find_nearest(v.co) for v in mesh.vertices]
        distances = np.array([hit[3] for hit in nearest], dtype=np.float64)
        for p in mesh.polygons:
            ids = p.vertices[:]
            gap = tree.find_nearest(p.center)[3]
            for i in ids:
                if gap > distances[i]:
                    distances[i] = gap
        body_dist = np.minimum(maximum, 1.8 * distances + bias)
        if tight is not None:
            face_dist = np.minimum(maximum, bias + 1.6 * distances)
            distance = np.where(tight, face_dist, body_dist)
        else:
            distance = body_dist
        normals = np.array([v.normal[:] for v in mesh.vertices], dtype=np.float64)
        if matrix.to_3x3().determinant() < 0:
            normals *= -1
        # Aim the cage along the corresponding high surface on steep acquired
        # detail. Ignore opposing hits from the far side of thin fingers.
        reference_normals = np.asarray([hit[1][:] for hit in nearest])
        if high.matrix_world.to_3x3().determinant() < 0:
            reference_normals *= -1
        aligned = np.sum(reference_normals*normals, axis=1) > 0.
        normals[aligned] = .4*normals[aligned] + .6*reference_normals[aligned]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        positions = np.array([v.co[:] for v in mesh.vertices], dtype=np.float64) + distance[:, None] * normals
        mesh.vertices.foreach_set('co', np.asarray(positions, dtype=np.float32).ravel())
        mesh.transform(matrix.inverted_safe())
        mesh.update()
        cage.matrix_world = matrix
        cage.hide_render = True
        p99 = float(np.percentile(distance, 99)) if len(distance) else float(maximum)
        yield cage, p99, max(p99*1.5, maximum*.5)
    finally:
        bpy.data.objects.remove(cage, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def _quad_uv_mask(mesh, resolution):
    """Rasterize UV interiors, excluding the atlas background and dilation margin."""
    from studio_bakes import _count_uv_overlaps
    mesh.calc_loop_triangles()
    uv = np.empty((len(mesh.loops), 2), np.float32)
    mesh.uv_layers.active.uv.foreach_get("vector", uv.ravel())
    indices = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("loops", indices.ravel())
    mask = _count_uv_overlaps(uv[indices], res=resolution) > 0
    if not mask.any():
        raise RefineError("Retopology UV atlas has no measurable interior texels")
    return mask


def _wire_retained_domains(obj, high, normal_image, ao_image):
    """Transfer all authored bindings. Sample newly projected geometry only on the new UV atlas."""
    _retain_source_materials(obj, high)
    if not high.data.uv_layers:
        atlas = obj.data.uv_layers.active.name
    else:
        atlas = obj.data.uv_layers[0].name
    required = {p.material_index for p in high.data.polygons}
    assigned = {p.material_index for p in obj.data.polygons}
    if required - assigned:
        raise RefineError(f"{obj.name}: retopology erased material domains {sorted(required - assigned)}")
    _prepare_materials(obj, needs_uv=False)
    for slot in obj.material_slots:
        mat = slot.material
        tree = mat.node_tree
        bsdf = _find_principled_bsdf(mat)
        # Implicit texture coordinates otherwise resolve to UV0 in some exporters.
        if high.data.uv_layers:
            original = tree.nodes.new("ShaderNodeUVMap")
            original.uv_map = obj.data.uv_layers.active.name
            for n in list(tree.nodes):
                if n.type == 'TEX_IMAGE' and not n.inputs['Vector'].is_linked:
                    tree.links.new(original.outputs[0], n.inputs['Vector'])
        uv = tree.nodes.new("ShaderNodeUVMap")
        uv.uv_map = atlas
        nrm = _image_node(tree, normal_image)
        ao = _image_node(tree, ao_image)
        for texture in (nrm, ao):
            tree.links.new(uv.outputs[0], texture.inputs['Vector'])
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.uv_map = atlas
        tree.links.new(nrm.outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs[0], bsdf.inputs["Normal"])
        _wire_occlusion(mat, ao.outputs["Color"])


def _bake_quad_material(obj, high, resolution):
    _prepare_materials(high, needs_uv=False)
    materials = {slot.material for slot in high.material_slots}
    shaders = [_find_principled_bsdf(m) for m in materials]
    if not all(shaders):
        raise RefineError("PBR rebaking requires glTF Principled materials")
    preserve_domains = len(materials) > 1 or any(
        b.inputs["Alpha"].is_linked or b.inputs["Alpha"].default_value < 1.0
        or b.inputs["Transmission Weight"].is_linked or b.inputs["Transmission Weight"].default_value > 0.0
        for b in shaders
    ) or any(m.node_tree.get_output_node('CYCLES').inputs['Volume'].is_linked for m in materials)
    emissive = any(b.inputs['Emission Color'].is_linked or
                   (max(b.inputs['Emission Color'].default_value[:3]) > 0 and
                    (b.inputs['Emission Strength'].is_linked or b.inputs['Emission Strength'].default_value > 0))
                   for b in shaders)
    emission_scale = max(1., *(b.inputs['Emission Strength'].default_value for b in shaders))
    covered = _quad_uv_mask(obj.data, resolution)
    obj.data.materials.clear()
    mat = bpy.data.materials.new(obj.name + "_QuadPBR")
    obj.data.materials.append(mat)
    tree = _ensure_material_nodes(mat)
    bsdf = _find_principled_bsdf(mat)
    channels = ['Normal', 'AO'] if preserve_domains else (
        ['BaseColor', 'MetallicRoughness', 'Normal', 'AO'] + (['Emissive'] if emissive else [])
    )
    _select_only(obj)
    high.select_set(True)
    extrusion = min(.08, max(.008, max(obj.dimensions) * .02))
    casts_shadow = obj.visible_shadow
    # Isolate this part and its own high-poly source so neighbouring parts never project onto or occlude it.
    other_vis = {}
    for other in bpy.context.scene.objects:
        if other not in (obj, high) and other.type == 'MESH':
            other_vis[other] = other.hide_render
            other.hide_render = True
    obj_hide = obj.hide_render
    high_hide = high.hide_render
    obj.hide_render = False
    high.hide_render = False
    try:
        obj.visible_shadow = False
        with _quad_projection_cage(obj, high, extrusion) as (cage, cage_p99, bounded_ray):
            return _bake_quad_channels(obj, high, resolution, mat, bsdf, tree, materials, channels,
                                      extrusion, cage, cage_p99, bounded_ray, emission_scale, emissive,
                                      covered, preserve_domains)
    finally:
        obj.visible_shadow = casts_shadow
        obj.hide_render = obj_hide
        high.hide_render = high_hide
        for other, was_hidden in other_vis.items():
            other.hide_render = was_hidden


def _bake_quad_channels(obj, high, resolution, mat, bsdf, tree, materials, channels,
                        extrusion, cage, cage_p99, bounded_ray, emission_scale, emissive, covered, preserve_domains):
    baked = {}
    margin_px = _bake_margin(resolution)
    normal_quality = None
    for name in ['Normal', 'ProjectionCoverage', *(channel for channel in channels if channel != 'Normal')]:
        color = name in ('BaseColor', 'Emissive')
        is_normal = name == 'Normal'
        img = bpy.data.images.new(obj.name + "_" + name, resolution, resolution, alpha=False,
                                  is_data=not color, float_buffer=is_normal)
        img.file_format = 'PNG'
        if not color:
            img.colorspace_settings.name = 'Non-Color'
        node = _image_node(tree, img)
        tree.nodes.active = node
        kind = {'Normal': 'NORMAL', 'AO': 'AO'}.get(name, 'EMIT')
        bpy.context.scene.cycles.samples = 16 if kind == 'AO' else 1
        with ExitStack() as stack:
            if kind == 'EMIT':
                stack.enter_context(_project_channel(materials, name, emission_scale))
            bake_kwargs = _filter_op_kwargs(
                bpy.ops.object.bake,
                dict(type=kind, normal_space='TANGENT', use_selected_to_active=True,
                     use_cage=cage is not None, cage_object=cage.name if cage else "", cage_extrusion=extrusion,
                     max_ray_distance=bounded_ray if cage is not None else 0.0,
                     margin=0 if name == 'ProjectionCoverage' else margin_px, margin_type='EXTEND',
                     use_clear=True, target='IMAGE_TEXTURES'),
            )
            result = bpy.ops.object.bake(**bake_kwargs)
            if 'FINISHED' not in result:
                raise RefineError(f"{name} bake failed on {obj.name}")
        if name == 'ProjectionCoverage':
            # A missed ray can produce a perfectly neutral normal. Measure hits independently.
            hits = _img_to_rgba(img)[:, :, 0][covered] > .5
            normal_quality.update(activeUVPixels=int(hits.size), projectionHitRatio=float(hits.mean()),
                                  retainedMaterialDomains=preserve_domains)
            tree.nodes.remove(node)
            bpy.data.images.remove(img)
            continue
        if is_normal:
            err_ratio, low_blue_ratio = _normal_quality({mat: node}, covered)
            retried = bool(bounded_ray and err_ratio > MISS_RATIO_LIMIT)
            if retried:
                original = _img_to_rgba(img)
                shorter = bounded_ray * .65
                retry = bpy.ops.object.bake(**{**bake_kwargs, 'max_ray_distance': shorter})
                pixels = _img_to_rgba(img)
                # A missed ray clears to a neutral normal. Reject a lower error
                # score if it simply discards previously mapped surface detail.
                def mapped_count(rgba):
                    return np.count_nonzero(np.max(np.abs(rgba[covered, :2]-.5), axis=1) > .005)
                score = _normal_quality({mat: node}, covered)
                if ('FINISHED' in retry and score[0] < err_ratio
                        and mapped_count(pixels) >= .99 * mapped_count(original)):
                    err_ratio, low_blue_ratio = score
                    bounded_ray = shorter
                else:
                    _rgba_to_img(img, original, pack=False)
                del pixels, original
            normal_quality = dict(
                errorPixelRatio=float(err_ratio),
                lowBlueRatio=float(low_blue_ratio),
                extrusionUsed=float(cage_p99),
                retried=retried,
                maxRayDistance=float(bounded_ray),
                usedCage=bool(cage is not None),
                marginPx=int(margin_px),
                floatBuffer=bool(img.is_float),
            )
            _pack_normal_png(img)
        else:
            img.pack()
        baked[name] = node.outputs['Color']
    if preserve_domains:
        _wire_retained_domains(obj, high, baked["Normal"].node.image, baked["AO"].node.image)
        return channels, normal_quality
    tree.links.new(baked['BaseColor'], bsdf.inputs['Base Color'])
    separate = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(baked['MetallicRoughness'], separate.inputs[0])
    tree.links.new(separate.outputs[1], bsdf.inputs['Roughness'])
    tree.links.new(separate.outputs[2], bsdf.inputs['Metallic'])
    normal = tree.nodes.new('ShaderNodeNormalMap')
    tree.links.new(baked['Normal'], normal.inputs['Color'])
    tree.links.new(normal.outputs[0], bsdf.inputs['Normal'])
    # Share the glTF ORM image across the three sockets. This also avoids a
    # second full-resolution color conversion in the exporter.
    orm = baked['MetallicRoughness'].node.image
    pixels = _img_to_rgba(orm)
    pixels[:, :, 0] = _img_to_rgba(baked['AO'].node.image)[:, :, 0]
    _rgba_to_img(orm, pixels, pack=False)
    _pack_normal_png(orm)
    _wire_occlusion(mat, separate.outputs[0])
    if emissive:
        tree.links.new(baked['Emissive'], bsdf.inputs['Emission Color'])
        bsdf.inputs['Emission Strength'].default_value = emission_scale
    return channels, normal_quality


def _op_quad_retopo(params, mesh_objects, limitations):
    targets, _ = _resolve_target_meshes(params, mesh_objects)
    count = _validate_int(params.get('targetFaces', 12000), 'targetFaces', 500, 150000)
    res = _validate_int(params.get('bakeResolution', 2048), 'bakeResolution', 512, 4096)
    flags = {k: _validate_bool(params.get(k, default), k) for k, default in
             [('symmetry', False), ('preserveSharp', True), ('transferWeights', True),
              ('faceRetopo', False), ('bakeMaps', True), ('optimizeTopology', True)]}
    guide = {}
    if flags['faceRetopo'] and params.get('faceGuidePath'):
        with open(params['faceGuidePath'], encoding='utf8') as handle:
            guide = json.load(handle)
    parts = []
    field_cache = {}  # scoped to this assembly, never share Blender mesh datablocks
    source_triangles = {obj: _mesh_triangle_count(obj.data) for obj in targets}
    total_triangles = sum(source_triangles.values())
    face = dict(face_retopo_applied=False, face_landmarks_hit=0, face_quad_count=0,
                eye_loop_rings=0, mouth_loop_rings=0)
    if flags['faceRetopo'] and not guide.get('detected'):
        limitations.append(guide.get('reason', 'No face guide supplied'))
    with _cycles_rest_pose():
        face_object = None
        bridge_dir = os.path.dirname(os.path.abspath(__file__))
        if bridge_dir not in sys.path:
            sys.path.insert(0, bridge_dir)
        from blender_extremity_repair import prepare_graft_tessellation, repair_eroded_extremities
        if guide.get('detected'):
            from blender_face_mask import fit_face_mask, visible_face_object
            face_object = visible_face_object(mesh_objects, guide)
            if face_object not in targets:
                limitations.append("No single targeted mesh owns the visible facial landmarks")
        for obj in targets:
            _ensure_unique_mesh_data(obj)
            budget = max(8, round(count * source_triangles[obj] / max(total_triangles, 1)))
            high = obj.copy()
            high.data = obj.data.copy()
            bpy.context.collection.objects.link(high)
            try:
                voxel = _quad_remesh(obj, high, budget, flags['symmetry'], flags['preserveSharp'], field_cache)
                patch_allowance = 960 if obj == face_object and budget >= 2000 else 0
                refined = _balance_quad_density(obj, budget - patch_allowance)
                if voxel or refined:
                    projection = obj.modifiers.new("Recover source surface", 'SHRINKWRAP')
                    projection.target = high
                    projection.wrap_method = 'NEAREST_SURFACEPOINT'
                    _apply_modifier_at_top(obj, projection)
                topo_opt_report = None
                if flags['optimizeTopology'] and len(obj.data.polygons) >= 16:
                    try:
                        from assetstudio_topo_optimizer import optimize_quad_topology
                        topo_opt_report = optimize_quad_topology(
                            obj,
                            target_surface_obj=high,
                            fair_iters=4,
                            equalize_iters=3,
                            fair_strength=0.35,
                            equalize_strength=0.25,
                            preserve_sharp_deg=42.0 if flags['preserveSharp'] else 75.0,
                            pin_boundaries=True,
                            max_drift_ratio=0.025,
                        )
                    except Exception as exc:
                        limitations.append(f"{obj.name}: topology optimization skipped ({exc})")
                repair = repair_eroded_extremities(obj, high, target_budget=budget,
                                                   face_guide=guide if obj == face_object else None)
                limitations.extend(repair.pop('limitations'))
                if obj == face_object:
                    result = fit_face_mask(obj, high, guide)
                    if result.get('reason'):
                        limitations.append(f"{obj.name}: {result['reason']}")
                    face.update(result)
                prepare_graft_tessellation(obj)
                _smart_quad_uv(obj, resolution=res, limitations=limitations)
                groups = _transfer_skin(obj, high) if flags['transferWeights'] else 0
                channels = []
                bake_quality = None
                if flags['bakeMaps']:
                    channels, bake_quality = _bake_quad_material(obj, high, res)
                    if bake_quality and bake_quality["errorPixelRatio"] > MISS_RATIO_LIMIT:
                        limitations.append(
                            f"{obj.name}: baked quad normal map has {bake_quality['errorPixelRatio']*100:.2f}% "
                            "low-blue miss pixels."
                        )
                else:
                    _retain_source_materials(obj, high)
                if attribute := obj.data.attributes.get("Face projection"):
                    obj.data.attributes.remove(attribute)
                _store_polygon_boundaries(obj.data)
                polys = obj.data.polygons
                part_entry = dict(name=obj.name, polygons=len(polys), quads=sum(len(p.vertices)==4 for p in polys),
                                  voxel_repair=voxel, weight_groups=groups, baked_channels=channels, **repair)
                if topo_opt_report is not None:
                    part_entry["topoOptimization"] = topo_opt_report
                if bake_quality is not None:
                    part_entry["bakeQuality"] = bake_quality
                parts.append(part_entry)
            finally:
                mesh = high.data
                bpy.data.objects.remove(high, do_unlink=True)
                bpy.data.meshes.remove(mesh)
    if not flags['transferWeights']:
        for obj in targets:
            for mod in list(obj.modifiers):
                if mod.type == 'ARMATURE':
                    obj.modifiers.remove(mod)
            obj.vertex_groups.clear()
    summary = dict(targeted_parts=[o.name for o in targets], targetFaces=count, parts=parts,
                   bakeMaps=flags['bakeMaps'], quad_ratio=sum(p['quads'] for p in parts) /
                   sum(p['polygons'] for p in parts), **face)
    baked_parts = [p for p in parts if "bakeQuality" in p]
    summary['extremity_patches_repaired'] = sum(p['extremity_patches_repaired'] for p in parts)
    for metric in ('max_surface_miss_before', 'max_surface_miss_after'):
        summary[metric] = max(p[metric] for p in parts)
    if baked_parts:
        worst = max(baked_parts, key=lambda p: (p["bakeQuality"]["errorPixelRatio"], p["bakeQuality"]["lowBlueRatio"]))
        summary["bakeQuality"] = {**worst["bakeQuality"], "part": worst["name"]}
    return summary


def _export_and_verify_glb(
    output_path: str,
    expected_mesh_count: int,
    required_maps: dict,
) -> dict[str, Any]:
    if not hasattr(bpy.ops.export_scene, "gltf"):
        raise RefineError("Blender glTF exporter (bpy.ops.export_scene.gltf) is unavailable.")

    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    stem = os.path.basename(output_path)
    tmp_path = os.path.join(parent_dir, f".{stem}.{os.getpid()}.tmp.glb")

    _ensure_object_mode()
    bpy.context.view_layer.update()

    export_kwargs = _filter_op_kwargs(
        bpy.ops.export_scene.gltf,
        {
            "filepath": tmp_path,
            "export_format": "GLB",
            "use_selection": False,
            "export_apply": False,
            "export_texcoords": True,
            "export_normals": True,
            "export_tangents": True,
            "export_attributes": any(obj.data.attributes.get("_AS_FACE") for obj in _get_mesh_objects()),
            "export_materials": "EXPORT",
            "export_skins": True,
            "export_all_influences": True,
            "export_animations": True,
            "export_morph": True,
            "export_yup": True,
            "export_image_format": "AUTO",
        },
    )

    try:
        res = bpy.ops.export_scene.gltf(**export_kwargs)
        if "FINISHED" not in res:
            raise RefineError(f"GLB export did not finish cleanly (result={res}).")
        verification = _verify_glb_binary(tmp_path, expected_mesh_count, required_maps)
        os.replace(tmp_path, output_path)
        return verification
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def main() -> int:
    op_name = "unknown"
    try:
        input_path, output_path, params = _parse_cli_args(sys.argv)
        raw_op = params.get("op")
        op_name = _validate_nonempty_str(raw_op, "op").strip()
        if op_name not in SUPPORTED_OPS:
            raise RefineError(
                f"Unsupported op '{op_name}'. Supported: {sorted(SUPPORTED_OPS)}."
            )

        if op_name != "inspect":
            if not output_path.strip():
                raise RefineError(f"Operation '{op_name}' requires a non-empty output GLB path.")
            if os.path.realpath(input_path) == os.path.realpath(output_path):
                raise RefineError(
                    "Output path must differ from input path; original GLB is immutable."
                )

        _reset_scene()
        _import_glb(input_path)
        blender_version = ".".join(str(v) for v in bpy.app.version)

        before = _snapshot_scene()
        if op_name == "inspect":
            _emit_result({
                "ok": True,
                "op": "inspect",
                "blender_version": blender_version,
                "input_path": input_path,
                "mesh_count": before["mesh_count"],
                "material_count": before["material_count"],
                "total_vertices": before["total_vertices"],
                "total_polygons": before["total_polygons"],
                "total_triangles": before["total_triangles"],
                "part_names": before["part_names"],
                "parts": before["parts"],
                "materials": before["materials"],
                "armatures": before["armatures"],
                "actions": before["actions"],
                "has_rig": before["has_rig"],
                "has_animations": before["has_animations"],
                "bounds_world": before["bounds_world"],
                "hierarchy": before["hierarchy"],
            })
            return 0

        mesh_objects = _get_mesh_objects()
        limitations: list[str] = []

        handlers = {
            "normalize": _op_normalize,
            "decimate": _op_decimate,
            "smooth": _op_smooth,
            "shade_smooth": _op_smooth,
            "recalc_normals": _op_recalc_normals,
            "merge_vertices": _op_merge_vertices,
            "smart_uv": _op_smart_uv,
            "subdivide": _op_subdivide,
            "material_color": _op_material_color,
            "quad_retopo": _op_quad_retopo,
        }
        details = handlers[op_name](params, mesh_objects, limitations)

        after = _snapshot_scene()
        targeted_names = set(details.get("targeted_parts", []))
        _check_unselected_unchanged(before, after, targeted_names)

        if before["armature_count"] != after["armature_count"]:
            raise RefineError(
                f"Consistency check failed: armature count changed "
                f"({before['armature_count']} -> {after['armature_count']})."
            )

        required_maps = {}
        if details.get("bakeMaps"):
            for obj in mesh_objects:
                if obj.name not in targeted_names:
                    continue
                for index in {face.material_index for face in obj.data.polygons}:
                    mat = obj.material_slots[index].material
                    if _find_principled_bsdf(mat):
                        keys = ("occlusionTexture", "normalTexture") if details.get("bakeMaps") else ("occlusionTexture",)
                        required_maps[mat.name] = keys
        save_blend_path = params.get("saveBlendPath")
        if save_blend_path:
            bpy.ops.file.pack_all()
            bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_path))
        export_info = _export_and_verify_glb(output_path, after["mesh_count"], required_maps)

        _emit_result({
            "ok": True,
            "op": op_name,
            "blender_version": blender_version,
            "input_path": input_path,
            "output_path": output_path,
            "triangles_before": before["total_triangles"],
            "triangles_after": after["total_triangles"],
            "vertices_before": before["total_vertices"],
            "vertices_after": after["total_vertices"],
            "part_names": after["part_names"],
            "parts_before": [
                {"name": p["name"], "triangles": p["triangles"], "vertices": p["vertices"]}
                for p in before["parts"]
            ],
            "parts_after": [
                {"name": p["name"], "triangles": p["triangles"], "vertices": p["vertices"]}
                for p in after["parts"]
            ],
            "preserved": {
                "hierarchy_objects": len(after["hierarchy"]),
                "armatures": after["armature_count"],
                "actions": after["action_count"],
                "materials": after["material_count"],
            },
            "details": details,
            "limitations": limitations,
            "export": export_info,
        })
        return 0

    except RefineError as exc:
        msg = str(exc)
        result = {"ok": False, "op": op_name, "error": msg}
        if isinstance(exc, QuadSolveError):
            result["code"] = "quad_solve_failed"
        _emit_result(result)
        print(f"ERROR [{op_name}]: {msg}", file=sys.stderr, flush=True)
        return 1
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _emit_result({"ok": False, "op": op_name, "error": msg})
        print(f"ERROR [{op_name}]: {msg}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
