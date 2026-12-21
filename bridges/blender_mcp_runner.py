"""Managed Blender 5.2.2 script runner for AssetStudio MCP `model_3d(action='blender_build')`.

Upgraded AAA Stylized Hard-Surface Pipeline:
  1. Executes agent-supplied Blender Python modeling script cleanly
  2. Applies modifiers, then either preserves named parts and pivots or grounds and joins by material
  3. Full Cycles PBR Texture Baking (1024-2048px unified atlas, exported inside GLB!):
     - BakedAO (Cycles Ambient Occlusion -> glTF Material Output.Occlusion + subtle crevice grounding)
     - BakedBaseColor (Cycles EMIT pass -> preserves ALL procedural wood grain, paint wear, stripes & metallic albedo)
     - BakedRoughness (Cycles EMIT pass -> preserves authored roughness variation)
     - BakedNormal (Cycles Tangent-Space NORMAL pass -> bakes ALL Bump/seam/rivet/wood-groove micro-detail into glTF!)
     - Optional BakedMetallic (when any material drives Metallic procedurally)
  4. Tangent-safe triangulation aligned to AO_UV & self-contained GLB export (WYSIWYG in Three.js WebGL!)
  5. Reference-aligned 4-view studio audit render (iso 3/4, top nose-left, front, side nose-left)
"""
from __future__ import annotations

import json
import math
import runpy
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
if len(argv) < 3:
    raise SystemExit("Usage: blender_mcp_runner.py -- <user_script.py> <out.glb> <meta.json> [options_json]")

USER_SCRIPT = Path(argv[0]).resolve()
OUT_GLB = Path(argv[1]).resolve()
OUT_META = Path(argv[2]).resolve()
OPTS = json.loads(argv[3]) if len(argv) > 3 else {}

BAKE_AO = bool(OPTS.get("bake_ao", True))
BAKE_PBR = bool(OPTS.get("bake_pbr", True))
AO_RES = max(512, min(4096, int(OPTS.get("ao_resolution", 1536))))
AO_SAMPLES = max(8, min(64, int(OPTS.get("ao_samples", 24))))
AO_STRENGTH = max(0.0, min(0.85, float(OPTS.get("ao_strength", 0.0))))
PRESERVE_PARTS = bool(OPTS.get("preserve_parts", False))
PRESERVE_WORLD = bool(OPTS.get("preserve_world_coords", PRESERVE_PARTS))
RENDER_4VIEW = bool(OPTS.get("render_4view", True))
RENDER_W = max(512, min(2048, int(OPTS.get("render_width", 1024))))
RENDER_H = max(512, min(2048, int(OPTS.get("render_height", 768))))
CAM_OPTS = dict(OPTS.get("camera_options") or {})
TILES_DIR = Path(OPTS["tiles_dir"]).resolve() if OPTS.get("tiles_dir") else OUT_GLB.parent / "_audit_tiles"
STAGE_ARGS = list(OPTS.get("stage_args") or [])

OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
OUT_META.parent.mkdir(parents=True, exist_ok=True)

# Reset scene cleanly
bpy.ops.wm.read_factory_settings(use_empty=True)
sys.argv = [str(USER_SCRIPT), "--", str(OUT_GLB), *[str(a) for a in STAGE_ARGS]]
if (USER_SCRIPT.parent / "studio_forms.py").is_file() and (USER_SCRIPT.parent / "controls.json").is_file():
    sys.path.append(str(USER_SCRIPT.parent))
runpy.run_path(str(USER_SCRIPT), run_name="__main__")

scene = bpy.context.scene
raw_meshes = [o for o in scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
if not raw_meshes:
    raise RuntimeError("Blender build script produced 0 mesh objects")

# 1. Apply all modifiers, normalize rotation/scale & guarantee outward face normals on every raw part!
bpy.ops.object.select_all(action="DESELECT")
flipped_parts_fixed = 0
for obj in raw_meshes:
    # A shared mesh cannot have separate islands in a common bake atlas.
    if PRESERVE_PARTS and obj.data.users > 1:
        obj.data = obj.data.copy()
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for mod in list(obj.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            pass
    if not PRESERVE_PARTS:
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
            # Outward centroid-dot sanity check catches open/non-manifold lofts facing inward!
            verts_co = [v.co for v in bm.verts]
            if verts_co:
                cx_o = sum(v.x for v in verts_co) / len(verts_co)
                cy_o = sum(v.y for v in verts_co) / len(verts_co)
                cz_o = sum(v.z for v in verts_co) / len(verts_co)
                ctr = Vector((cx_o, cy_o, cz_o))
                dot_sum = 0.0
                area_sum = 0.0
                for f in bm.faces:
                    a = f.calc_area()
                    if a > 1e-8:
                        dot_sum += (f.calc_center_median() - ctr).dot(f.normal) * a
                        area_sum += a
                if area_sum > 1e-6 and dot_sum < -1e-4:
                    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
                    flipped_parts_fixed += 1
        bm.to_mesh(me)
        bm.free()
        me.update()
    except Exception:
        pass
    obj.select_set(False)

# 2. Ground cleanly at Z=0 & center X/Y
bpy.context.view_layer.update()
min_x = min_y = min_z = 1e9
max_x = max_y = max_z = -1e9
for obj in raw_meshes:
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
cz_orig = 0.5 * (min_z + max_z)
if not PRESERVE_WORLD:
    shift = Vector((-cx, -cy, -min_z))
    roots = set()
    for obj in raw_meshes:
        if PRESERVE_PARTS:
            while obj.parent is not None:
                obj = obj.parent
        if obj.parent is None:
            roots.add(obj)
    for obj in roots:
        obj.location += shift
    bpy.context.view_layer.update()
    cam_center = Vector((0.0, 0.0, 0.5 * (max_z - min_z)))
else:
    cam_center = Vector((cx, cy, cz_orig))

# 3. A named part stays independent even if its material is shared across the assembly.
groups: dict[str, list[bpy.types.Object]] = {}
for obj in raw_meshes:
    mname = obj.data.materials[0].name if (obj.data.materials and obj.data.materials[0]) else "__default__"
    groups.setdefault(obj.name if PRESERVE_PARTS else mname, []).append(obj)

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

# Ensure smooth shading & primary UVMap on every welded part
for obj in mesh_objs:
    me = obj.data
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    me.update()

# 4. Real Cycles Full PBR + Ambient Occlusion Atlas Baking (exported natively inside GLB!)
ao_baked = False
pbr_baked = False
base_color_baked = False
roughness_baked = False
normal_baked = False
metallic_baked = False
ao_error = None
baked_material_count = 0
baked_maps: list[str] = []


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


if BAKE_AO or BAKE_PBR:
    try:
        opaque_objs = [
            o for o in mesh_objs
            if any(_is_opaque_pbr_mat(m) for m in o.data.materials)
        ]
        opaque_mats = []
        seen_mat_ids = set()
        for o in opaque_objs:
            for m in o.data.materials:
                if _is_opaque_pbr_mat(m) and m.as_pointer() not in seen_mat_ids:
                    seen_mat_ids.add(m.as_pointer())
                    opaque_mats.append(m)

        if opaque_objs and opaque_mats:
            # Unwrap clean non-overlapping UV2 ("AO_UV") across all opaque welded parts together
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
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.012)
            bpy.ops.object.mode_set(mode="OBJECT")

            # Prepare Cycles CPU bake settings
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
            scene.cycles.use_denoising = False
            scene.render.bake.margin = 8
            scene.render.bake.use_clear = True

            if not scene.world:
                scene.world = bpy.data.worlds.new("BakeWorld")
            if hasattr(scene.world, "light_settings"):
                scene.world.light_settings.distance = 0.55

            # Snapshot original material wiring before any bake passes
            mat_snaps = []
            any_normal_linked = False
            any_metal_linked = False
            for mat in opaque_mats:
                nt = mat.node_tree
                bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                mat_out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
                if not mat_out:
                    mat_out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                if not bsdf or not mat_out:
                    continue
                surf_in = mat_out.inputs["Surface"]
                orig_surf = surf_in.links[0].from_socket if surf_in.is_linked else bsdf.outputs["BSDF"]
                base_in = bsdf.inputs["Base Color"]
                rough_in = bsdf.inputs["Roughness"]
                metal_in = bsdf.inputs["Metallic"]
                norm_in = bsdf.inputs["Normal"]
                if norm_in.is_linked:
                    any_normal_linked = True
                if metal_in.is_linked:
                    any_metal_linked = True
                bake_node = nt.nodes.new("ShaderNodeTexImage")
                bake_node.name = "__TEMP_PBR_BAKE__"
                mat_snaps.append({
                    "mat": mat,
                    "nt": nt,
                    "bsdf": bsdf,
                    "mat_out": mat_out,
                    "orig_surf": orig_surf,
                    "base_sock": base_in.links[0].from_socket if base_in.is_linked else None,
                    "base_val": tuple(base_in.default_value),
                    "rough_sock": rough_in.links[0].from_socket if rough_in.is_linked else None,
                    "rough_val": float(rough_in.default_value),
                    "metal_sock": metal_in.links[0].from_socket if metal_in.is_linked else None,
                    "metal_val": float(metal_in.default_value),
                    "norm_linked": bool(norm_in.is_linked),
                    "bake_node": bake_node,
                })

            def _select_bake_target(img: bpy.types.Image) -> None:
                for s in mat_snaps:
                    nt = s["nt"]
                    bn = s["bake_node"]
                    bn.image = img
                    for n in nt.nodes:
                        n.select = False
                    bn.select = True
                    nt.nodes.active = bn
                bpy.ops.object.select_all(action="DESELECT")
                for obj in opaque_objs:
                    obj.select_set(True)
                bpy.context.view_layer.objects.active = opaque_objs[0]

            # Pass 1: Cycles Ambient Occlusion
            ao_img = None
            if BAKE_AO:
                ao_img = bpy.data.images.new("BakedAO", width=AO_RES, height=AO_RES, alpha=False, is_data=True)
                ao_img.colorspace_settings.name = "Non-Color"
                scene.cycles.samples = AO_SAMPLES
                _select_bake_target(ao_img)
                bpy.ops.object.bake(type="AO")
                ao_img.pack()
                ao_baked = True
                baked_maps.append("BakedAO")

            # Pass 2-5: Full PBR Texture Baking (BaseColor + Roughness + optional Metallic + Tangent Normal)
            bc_img = None
            rough_img = None
            metal_img = None
            norm_img = None
            temp_nodes_per_mat: dict[int, list[bpy.types.Node]] = {id(s["mat"]): [] for s in mat_snaps}

            if BAKE_PBR:
                # Pass 2: Normal Map (Tangent Space) BEFORE modifying BSDF links
                if any_normal_linked:
                    norm_img = bpy.data.images.new("BakedNormal", width=AO_RES, height=AO_RES, alpha=False, is_data=True)
                    norm_img.colorspace_settings.name = "Non-Color"
                    scene.cycles.samples = 1
                    scene.render.bake.normal_space = "TANGENT"
                    _select_bake_target(norm_img)
                    bpy.ops.object.bake(type="NORMAL")
                    norm_img.pack()
                    normal_baked = True
                    baked_maps.append("BakedNormal")

                # Pass 3: Base Color (EMIT pass - exact for both metallic & dielectric materials + AO crevice grounding)
                bc_img = bpy.data.images.new("BakedBaseColor", width=AO_RES, height=AO_RES, alpha=False, is_data=False)
                bc_img.colorspace_settings.name = "sRGB"
                for s in mat_snaps:
                    nt = s["nt"]
                    tlist = temp_nodes_per_mat[id(s["mat"])]
                    em = nt.nodes.new("ShaderNodeEmission")
                    em.inputs["Strength"].default_value = 1.0
                    tlist.append(em)
                    s["temp_em"] = em

                    if ao_img is not None and AO_STRENGTH > 0.001:
                        uv_n = nt.nodes.new("ShaderNodeUVMap")
                        uv_n.uv_map = "AO_UV"
                        ao_t = nt.nodes.new("ShaderNodeTexImage")
                        ao_t.image = ao_img
                        mix = nt.nodes.new("ShaderNodeMix")
                        mix.data_type = "RGBA"
                        mix.blend_type = "MULTIPLY"
                        mix.inputs["Factor"].default_value = AO_STRENGTH
                        nt.links.new(uv_n.outputs["UV"], ao_t.inputs["Vector"])
                        if s["base_sock"] is not None:
                            nt.links.new(s["base_sock"], mix.inputs[6])
                        else:
                            mix.inputs[6].default_value = s["base_val"]
                        nt.links.new(ao_t.outputs["Color"], mix.inputs[7])
                        nt.links.new(mix.outputs[2], em.inputs["Color"])
                        tlist.extend([uv_n, ao_t, mix])
                    else:
                        if s["base_sock"] is not None:
                            nt.links.new(s["base_sock"], em.inputs["Color"])
                        else:
                            em.inputs["Color"].default_value = s["base_val"]

                    surf_in = s["mat_out"].inputs["Surface"]
                    for lnk in list(surf_in.links):
                        nt.links.remove(lnk)
                    nt.links.new(em.outputs["Emission"], surf_in)

                scene.cycles.samples = 1
                _select_bake_target(bc_img)
                bpy.ops.object.bake(type="EMIT")
                bc_img.pack()
                base_color_baked = True
                baked_maps.append("BakedBaseColor")

                # Pass 4: Roughness (EMIT pass - exact linear roughness preservation)
                rough_img = bpy.data.images.new("BakedRoughness", width=AO_RES, height=AO_RES, alpha=False, is_data=True)
                rough_img.colorspace_settings.name = "Non-Color"
                for s in mat_snaps:
                    nt = s["nt"]
                    em = s["temp_em"]
                    for lnk in list(em.inputs["Color"].links):
                        nt.links.remove(lnk)
                    if s["rough_sock"] is not None:
                        nt.links.new(s["rough_sock"], em.inputs["Color"])
                    else:
                        rv = s["rough_val"]
                        em.inputs["Color"].default_value = (rv, rv, rv, 1.0)
                scene.cycles.samples = 1
                _select_bake_target(rough_img)
                bpy.ops.object.bake(type="EMIT")
                rough_img.pack()
                roughness_baked = True
                baked_maps.append("BakedRoughness")

                # Pass 5: Metallic (only if any opaque material drives Metallic procedurally)
                if any_metal_linked:
                    metal_img = bpy.data.images.new("BakedMetallic", width=AO_RES, height=AO_RES, alpha=False, is_data=True)
                    metal_img.colorspace_settings.name = "Non-Color"
                    for s in mat_snaps:
                        nt = s["nt"]
                        em = s["temp_em"]
                        for lnk in list(em.inputs["Color"].links):
                            nt.links.remove(lnk)
                        if s["metal_sock"] is not None:
                            nt.links.new(s["metal_sock"], em.inputs["Color"])
                        else:
                            mv = s["metal_val"]
                            em.inputs["Color"].default_value = (mv, mv, mv, 1.0)
                    scene.cycles.samples = 1
                    _select_bake_target(metal_img)
                    bpy.ops.object.bake(type="EMIT")
                    metal_img.pack()
                    metallic_baked = True
                    baked_maps.append("BakedMetallic")

                pbr_baked = True

            # Wire clean glTF-2.0-native Principled BSDF textures on every opaque material
            gltf_ao_group = bpy.data.node_groups.get("glTF Material Output")
            if ao_img is not None and gltf_ao_group is None:
                gltf_ao_group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
                gltf_ao_group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")

            for s in mat_snaps:
                nt = s["nt"]
                bsdf = s["bsdf"]
                mat_out = s["mat_out"]
                # Clean up temporary bake nodes
                if s["bake_node"].name in nt.nodes:
                    nt.nodes.remove(s["bake_node"])
                for tn in temp_nodes_per_mat.get(id(s["mat"]), []):
                    if tn.name in nt.nodes:
                        nt.nodes.remove(tn)
                # Restore BSDF -> Material Output
                surf_in = mat_out.inputs["Surface"]
                for lnk in list(surf_in.links):
                    nt.links.remove(lnk)
                nt.links.new(bsdf.outputs["BSDF"], surf_in)

                uv_node = nt.nodes.new("ShaderNodeUVMap")
                uv_node.uv_map = "AO_UV"

                if bc_img is not None:
                    for lnk in list(bsdf.inputs["Base Color"].links):
                        nt.links.remove(lnk)
                    bc_tex = nt.nodes.new("ShaderNodeTexImage")
                    bc_tex.image = bc_img
                    nt.links.new(uv_node.outputs["UV"], bc_tex.inputs["Vector"])
                    nt.links.new(bc_tex.outputs["Color"], bsdf.inputs["Base Color"])

                if rough_img is not None:
                    for lnk in list(bsdf.inputs["Roughness"].links):
                        nt.links.remove(lnk)
                    r_tex = nt.nodes.new("ShaderNodeTexImage")
                    r_tex.image = rough_img
                    nt.links.new(uv_node.outputs["UV"], r_tex.inputs["Vector"])
                    nt.links.new(r_tex.outputs["Color"], bsdf.inputs["Roughness"])

                if metal_img is not None:
                    for lnk in list(bsdf.inputs["Metallic"].links):
                        nt.links.remove(lnk)
                    m_tex = nt.nodes.new("ShaderNodeTexImage")
                    m_tex.image = metal_img
                    nt.links.new(uv_node.outputs["UV"], m_tex.inputs["Vector"])
                    nt.links.new(m_tex.outputs["Color"], bsdf.inputs["Metallic"])

                if norm_img is not None and s["norm_linked"]:
                    for lnk in list(bsdf.inputs["Normal"].links):
                        nt.links.remove(lnk)
                    n_tex = nt.nodes.new("ShaderNodeTexImage")
                    n_tex.image = norm_img
                    n_map = nt.nodes.new("ShaderNodeNormalMap")
                    n_map.space = "TANGENT"
                    n_map.uv_map = "AO_UV"
                    n_map.inputs["Strength"].default_value = 1.0
                    nt.links.new(uv_node.outputs["UV"], n_tex.inputs["Vector"])
                    nt.links.new(n_tex.outputs["Color"], n_map.inputs["Color"])
                    nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])

                if ao_img is not None and gltf_ao_group is not None:
                    ao_tex = nt.nodes.new("ShaderNodeTexImage")
                    ao_tex.image = ao_img
                    nt.links.new(uv_node.outputs["UV"], ao_tex.inputs["Vector"])
                    out_grp = nt.nodes.new("ShaderNodeGroup")
                    out_grp.node_tree = gltf_ao_group
                    nt.links.new(ao_tex.outputs["Color"], out_grp.inputs["Occlusion"])

                s["mat"].use_backface_culling = False
                baked_material_count += 1

            # Set AO_UV as primary render UV on all baked objects so glTF tangents align 100% with BakedNormal!
            for obj in opaque_objs:
                if "AO_UV" in obj.data.uv_layers:
                    obj.data.uv_layers.active = obj.data.uv_layers["AO_UV"]
                    obj.data.uv_layers["AO_UV"].active_render = True
    except Exception as exc:
        ao_error = str(exc)
        print(f"PBR_BAKE_WARN: {exc}")

# 5. Triangulate cleanly for zero glTF tangent warnings & count triangles
total_tris = 0
for obj in mesh_objs:
    mod = obj.modifiers.new("TriangulateForGLTF", "TRIANGULATE")
    mod.keep_custom_normals = True
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except Exception:
        pass
    obj.select_set(False)
    total_tris += len(obj.data.polygons)

# 6. Export GLB (glTF 2.0 Y-up, WYSIWYG embedded PBR textures + tangents!)
bpy.ops.object.select_all(action="DESELECT")
for obj in mesh_objs:
    obj.select_set(True)
    if PRESERVE_PARTS:
        parent = obj.parent
        while parent is not None:
            if parent.type == "EMPTY":
                parent.select_set(True)
            parent = parent.parent

bpy.ops.export_scene.gltf(
    filepath=str(OUT_GLB),
    export_format="GLB",
    use_selection=True,
    export_yup=True,
    export_apply=True,
    export_normals=True,
    export_tangents=True,
    export_extras=True,
    export_materials="EXPORT",
)

# 7. Reference-Aligned 4-View Studio Audit Render
# Matches reference sheet layout exactly:
#   Top-Left:  3/4 elevated isometric (nose toward bottom-left!)
#   Top-Right: Top-down orthographic (nose pointing LEFT!)
#   Bot-Left:  Front orthographic (straight at bow)
#   Bot-Right: Side orthographic (nose pointing LEFT!)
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
            # Warm-neutral studio reflection world + pure studio white AgX camera backdrop (matches blueprint 1:1!)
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

        span = max(max_x - min_x, max_y - min_y, max_z - min_z, 0.35)
        center = cam_center
        l_scale = max(0.55, span / 5.5)
        _add_light("AuditKey", 460 * (l_scale ** 2), center + Vector((-3.2, -3.6, 4.4)) * l_scale, (44, 0, -40), size=3.8 * l_scale)
        _add_light("AuditFill", 210 * (l_scale ** 2), center + Vector((3.6, -2.2, 2.6)) * l_scale, (60, 0, 58), size=4.6 * l_scale)
        _add_light("AuditRim", 300 * (l_scale ** 2), center + Vector((0.3, 4.2, 3.2)) * l_scale, (-46, 0, 180), size=3.8 * l_scale)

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

        ortho_margin = float(CAM_OPTS.get("ortho_margin", 1.32))
        ortho_scale = span * max(1.08, min(2.0, ortho_margin))
        iso_az = math.radians(float(CAM_OPTS.get("iso_azimuth", 42.0)))
        iso_el = math.radians(float(CAM_OPTS.get("iso_elevation", 30.0)))
        iso_dist = span * float(CAM_OPTS.get("iso_distance", 1.82))
        iso_loc = center + Vector((
            iso_dist * math.cos(iso_el) * math.sin(iso_az),
            -iso_dist * math.cos(iso_el) * math.cos(iso_az),
            iso_dist * math.sin(iso_el),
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
            ("top", center + Vector((0.0, 0.0, span * 2.2)), center, "ORTHO", ortho_scale, "X"),
            ("front", center + Vector((0.0, -span * 2.2, 0.0)), center, "ORTHO", ortho_scale, "Y"),
            ("side", center + Vector((span * 2.2, 0.0, 0.0)), center, "ORTHO", ortho_scale, "Y"),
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
        print(f"RENDER_4VIEW_WARN: {exc}")

packed_images = [
    {"name": img.name, "width": img.size[0], "height": img.size[1]}
    for img in bpy.data.images
    if img.size[0] > 0 and img.size[1] > 0
]
uv_names = sorted({uv.name for o in mesh_objs for uv in o.data.uv_layers})

meta = {
    "ok": True,
    "meshCount": len(mesh_objs),
    "preserveParts": PRESERVE_PARTS,
    "partNames": [o.name for o in mesh_objs],
    "rawParts": len(raw_meshes),
    "triangles": total_tris,
    "aoBaked": ao_baked,
    "pbrBaked": pbr_baked,
    "baseColorBaked": base_color_baked,
    "roughnessBaked": roughness_baked,
    "normalBaked": normal_baked,
    "metallicBaked": metallic_baked,
    "bakedMaps": baked_maps,
    "flippedPartsFixed": flipped_parts_fixed,
    "aoError": ao_error,
    "aoResolution": AO_RES if (ao_baked or pbr_baked) else None,
    "bakedMaterialCount": baked_material_count,
    "uvLayers": uv_names,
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
print("BLENDER_MCP_BUILD_OK:", json.dumps(meta, ensure_ascii=False))
