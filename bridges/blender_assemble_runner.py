"""Managed Blender 5.2.2 modular component assembly runner for AssetStudio MCP `model_3d(action='assemble_components')`.

Imports multiple verified component GLBs (each with its own dedicated 1.5K-2K baked PBR/Normal/Roughness/AO texture set!),
applies optional mount transforms, preserves ALL component materials and textures intact (UDIM-grade texel density!),
grounds at Z=0, exports a unified self-contained GLB, and renders full uncompressed 1024x768 4-view studio audit tiles.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
if len(argv) < 3:
    raise SystemExit("Usage: blender_assemble_runner.py -- <manifest.json> <out.glb> <meta.json>")

MANIFEST_PATH = Path(argv[0]).resolve()
OUT_GLB = Path(argv[1]).resolve()
OUT_META = Path(argv[2]).resolve()

MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
COMPONENTS = list(MANIFEST.get("components") or [])
if not COMPONENTS:
    raise RuntimeError("assemble_components requires at least 1 component")

RENDER_4VIEW = bool(MANIFEST.get("render_4view", True))
RENDER_W = max(512, min(2048, int(MANIFEST.get("render_width", 1024))))
RENDER_H = max(512, min(2048, int(MANIFEST.get("render_height", 768))))
CAM_OPTS = dict(MANIFEST.get("camera_options") or {})
TILES_DIR = Path(MANIFEST["tiles_dir"]).resolve() if MANIFEST.get("tiles_dir") else OUT_GLB.parent / "_audit_tiles"

OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
OUT_META.parent.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

imported_roots: list[bpy.types.Object] = []
component_summaries: list[dict] = []

for idx, comp in enumerate(COMPONENTS):
    glb_path = Path(str(comp["glb_path"])).expanduser().resolve()
    if not glb_path.is_file():
        raise FileNotFoundError(f"Component GLB not found: {glb_path}")
    comp_label = str(comp.get("label") or comp.get("name") or f"Comp_{idx+1}")
    before = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    new_objs = [o for o in scene.objects if o not in before]

    # Create a clean parent Empty for this component so optional offset/rot/scale applies uniformly
    pivot = bpy.data.objects.new(f"Slot_{comp_label}", None)
    scene.collection.objects.link(pivot)
    top_new = [o for o in new_objs if o.parent is None]
    for o in top_new:
        o.parent = pivot

    off = comp.get("offset") or [0.0, 0.0, 0.0]
    rot_deg = comp.get("rotation_deg") or [0.0, 0.0, 0.0]
    scl = comp.get("scale") or [1.0, 1.0, 1.0]
    pivot.location = Vector((float(off[0]), float(off[1]), float(off[2])))
    pivot.rotation_euler = Euler(
        (math.radians(float(rot_deg[0])), math.radians(float(rot_deg[1])), math.radians(float(rot_deg[2]))),
        "XYZ",
    )
    pivot.scale = Vector((float(scl[0]), float(scl[1]), float(scl[2])))

    # Prefix mesh & material names with component slot so materials never collide across components
    mesh_count = 0
    tri_count = 0
    seen_mats = set()
    for o in new_objs:
        if o.type == "MESH":
            mesh_count += 1
            o.name = f"{comp_label}__{o.name}"
            tri_count += len(o.data.polygons)
            for m in o.data.materials:
                if m and id(m) not in seen_mats:
                    seen_mats.add(id(m))
                    if not m.name.startswith(f"{comp_label}__"):
                        m.name = f"{comp_label}__{m.name}"
                    m.use_backface_culling = False
    imported_roots.append(pivot)
    component_summaries.append({
        "label": comp_label,
        "meshes": mesh_count,
        "triangles": tri_count,
    })

bpy.context.view_layer.update()

mesh_objs = [o for o in scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
if not mesh_objs:
    raise RuntimeError("Assembled scene produced 0 mesh objects")

# Ground assembled model cleanly at Z=0 and center X/Y
min_x = min_y = min_z = 1e9
max_x = max_y = max_z = -1e9
for obj in mesh_objs:
    for corner in obj.bound_box:
        wc = obj.matrix_world @ Vector(corner)
        min_x = min(min_x, wc.x)
        max_x = max(max_x, wc.x)
        min_y = min(min_y, wc.y)
        max_y = max(max_y, wc.y)
        min_z = min(min_z, wc.z)
        max_z = max(max_z, wc.z)

cx = 0.5 * (min_x + max_x)
cy = 0.5 * (min_y + max_y)
shift = Vector((-cx, -cy, -min_z))
for root in imported_roots:
    root.location += shift
bpy.context.view_layer.update()

# Pack all imported textures & export unified self-contained GLB (preserving all dedicated PBR maps!)
try:
    bpy.ops.file.pack_all()
except Exception:
    pass

bpy.ops.object.select_all(action="DESELECT")
for obj in scene.objects:
    if obj.type in ("MESH", "EMPTY"):
        obj.select_set(True)

bpy.ops.export_scene.gltf(
    filepath=str(OUT_GLB),
    export_format="GLB",
    use_selection=True,
    export_yup=True,
    export_apply=True,
    export_normals=True,
    export_tangents=True,
    export_materials="EXPORT",
)

# Full Uncompressed 1024x768 4-View Studio Audit Render
tile_paths: dict[str, str] = {}
if RENDER_4VIEW:
    try:
        TILES_DIR.mkdir(parents=True, exist_ok=True)
        world = bpy.data.worlds.new("AuditStudioWorld")
        scene.world = world
        world.use_nodes = True
        w_nt = world.node_tree
        bg = w_nt.nodes.get("Background")
        w_out = next((n for n in w_nt.nodes if n.type == "OUTPUT_WORLD"), None)
        if bg and w_out:
            bg.inputs["Color"].default_value = (0.33, 0.31, 0.29, 1.0)
            bg.inputs["Strength"].default_value = 0.80
            lp = w_nt.nodes.new("ShaderNodeLightPath")
            cam_bg = w_nt.nodes.new("ShaderNodeBackground")
            cam_bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            cam_bg.inputs["Strength"].default_value = 3.2
            mx = w_nt.nodes.new("ShaderNodeMixShader")
            w_nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
            w_nt.links.new(bg.outputs[0], mx.inputs[1])
            w_nt.links.new(cam_bg.outputs[0], mx.inputs[2])
            w_nt.links.new(mx.outputs[0], w_out.inputs[0])

        def _add_light(name: str, energy: float, loc, rot, size: float = 3.5):
            ld = bpy.data.lights.new(name, type="AREA")
            ld.energy = energy
            ld.size = size
            lo = bpy.data.objects.new(name, ld)
            scene.collection.objects.link(lo)
            lo.location = loc
            lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot), "XYZ")

        span = max(max_x - min_x, max_y - min_y, max_z - min_z, 0.5)
        cz = 0.5 * (max_z - min_z)
        center = Vector((0.0, 0.0, cz))
        e_scale = max(0.25, (span / 2.2) ** 2)
        _add_light("AuditKey", 440 * e_scale, center + Vector((-1.35 * span, -1.55 * span, 1.95 * span)), (42, 0, -40), size=1.8 * span)
        _add_light("AuditFill", 240 * e_scale, center + Vector((1.55 * span, -0.90 * span, 1.15 * span)), (58, 0, 58), size=2.1 * span)
        _add_light("AuditRim", 280 * e_scale, center + Vector((0.10 * span, 1.90 * span, 1.45 * span)), (-45, 0, 180), size=1.7 * span)

        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 24
        scene.cycles.use_denoising = True
        scene.render.resolution_x = RENDER_W
        scene.render.resolution_y = RENDER_H
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.compression = 0
        scene.view_settings.view_transform = "AgX"

        cam_data = bpy.data.cameras.new("AuditCam")
        cam = bpy.data.objects.new("AuditCam", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam
        ortho_margin = float(CAM_OPTS.get("ortho_margin", 1.24))
        ortho_scale = span * max(1.05, min(2.0, ortho_margin))
        iso_az = math.radians(float(CAM_OPTS.get("iso_azimuth", 42.0)))
        iso_el = math.radians(float(CAM_OPTS.get("iso_elevation", 32.0)))
        iso_dist = span * float(CAM_OPTS.get("iso_distance", 1.62))
        iso_loc = Vector((
            iso_dist * math.cos(iso_el) * math.sin(iso_az),
            -iso_dist * math.cos(iso_el) * math.cos(iso_az),
            cz + iso_dist * math.sin(iso_el),
        ))
        hide_in_views = CAM_OPTS.get("hide_in_views") if isinstance(CAM_OPTS.get("hide_in_views"), dict) else {}
        mesh_by_name = {o.name: o for o in mesh_objs}
        for view_tag, raw_hide in hide_in_views.items():
            req_hide = [str(x) for x in (raw_hide or [])]
            missing_hide = [n for n in req_hide if n not in mesh_by_name]
            if missing_hide:
                raise ValueError(
                    f"hide_in_views[{view_tag!r}] references unknown object(s): {missing_hide!r} "
                    f"(available: {sorted(mesh_by_name)})"
                )

        views = [
            ("iso", iso_loc, center, "PERSP", float(CAM_OPTS.get("iso_lens", 45.0)), "Y"),
            ("top", Vector((0.0, 0.0, cz + span * 2.1)), center, "ORTHO", ortho_scale, "X"),
            ("front", Vector((0.0, -span * 2.0, cz + 0.02)), center, "ORTHO", ortho_scale, "Y"),
            ("side", Vector((span * 2.0, 0.0, cz + 0.02)), center, "ORTHO", ortho_scale, "Y"),
        ]
        for tag, loc, tgt, ctype, val, up_axis in views:
            hidden_names = [str(x) for x in (hide_in_views.get(tag) or [])]
            hidden_objs = [mesh_by_name[n] for n in hidden_names]
            for o in hidden_objs:
                o.hide_render = True
            cam.location = loc
            direction = (tgt - loc).normalized()
            q = direction.to_track_quat("-Z", up_axis)
            if tag == "top":
                q = Euler((0.0, 0.0, math.pi / 2.0), "XYZ").to_quaternion()
            cam.rotation_euler = q.to_euler()
            cam_data.type = ctype
            if ctype == "PERSP":
                cam_data.lens = val
            else:
                cam_data.ortho_scale = val
            tp = TILES_DIR / f"tile_{tag}.png"
            scene.render.filepath = str(tp)
            bpy.ops.render.render(write_still=True)
            tile_paths[tag] = str(tp)
            for o in hidden_objs:
                o.hide_render = False
    except ValueError:
        raise
    except Exception as exc:
        print(f"ASSEMBLE_4VIEW_WARN: {exc}")

packed_images = [
    {"name": img.name, "width": img.size[0], "height": img.size[1]}
    for img in bpy.data.images
    if img.size[0] > 0 and img.size[1] > 0
]
total_tris = sum(len(o.data.polygons) for o in mesh_objs)
meta = {
    "ok": True,
    "componentCount": len(COMPONENTS),
    "components": component_summaries,
    "meshCount": len(mesh_objs),
    "triangles": total_tris,
    "embeddedImages": packed_images,
    "bounds": {
        "width": round(max_x - min_x, 3),
        "depth": round(max_y - min_y, 3),
        "height": round(max_z - min_z, 3),
    },
    "glbBytes": OUT_GLB.stat().st_size,
    "tiles": tile_paths,
}
OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("BLENDER_MCP_ASSEMBLE_OK:", json.dumps(meta, ensure_ascii=False))
