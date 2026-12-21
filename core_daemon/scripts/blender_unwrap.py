"""Blender bridge: unwrap the meshes of a grey GLB with `studio_uv` and write it back with its node names,
transforms and hierarchy unchanged.

Usage: blender --background --python blender_unwrap.py -- <in_glb> <out_glb> <report_json> [options_json]
Options: {"atlasSize": 2048, "creaseDeg": 43.0}
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import studio_uv  # noqa: E402


def _argv() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def _prepare_uv_layer(mesh) -> None:
    """Only edit UV0. Keep all auxiliary layers and bind existing images to a snapshot of UV0."""
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
        return
    mesh.uv_layers.active_index = 0
    original = mesh.uv_layers[0].name
    saved = None
    for i, mat in enumerate(mesh.materials):
        if not mat or not mat.node_tree or not any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes):
            continue
        if saved is None:
            if len(mesh.uv_layers) >= 8:
                raise RuntimeError("UV repair needs a free layer for existing texture coordinates")
            saved = mesh.uv_layers.new(name="Source UV", do_init=True)
            mesh.uv_layers.active_index = 0
        if mat.users > 1:
            mesh.materials[i] = mat = mat.copy()
        tree = mat.node_tree
        for node in list(tree.nodes):
            if node.type == "UVMAP" and node.uv_map in ("", original):
                node.uv_map = saved.name
            elif node.type == "TEX_IMAGE" and not node.inputs["Vector"].is_linked:
                uv = tree.nodes.new("ShaderNodeUVMap")
                uv.uv_map = saved.name
                tree.links.new(uv.outputs[0], node.inputs["Vector"])
    mesh.uv_layers[0].active_render = True


def _one_object_per_mesh(objects) -> list:
    """Instances share one mesh datablock; unwrapping the first one unwraps all of them."""
    seen: set[int] = set()
    unique = []
    for ob in objects:
        if ob.data.as_pointer() in seen:
            continue
        seen.add(ob.data.as_pointer())
        unique.append(ob)
    return unique


def _uv_report(objects) -> list[dict]:
    rows = []
    for ob in objects:
        mesh = ob.data
        layer = mesh.uv_layers.active
        rows.append({"name": ob.name, "faces": len(mesh.polygons), "hasUv": layer is not None,
                     "uvLayers": [ly.name for ly in mesh.uv_layers]})
    return rows


def main() -> None:
    args = _argv()
    if len(args) < 3:
        raise SystemExit("Usage: blender_unwrap.py -- <in_glb> <out_glb> <report_json> [options_json]")
    in_glb, out_glb, report_json = (Path(a).resolve() for a in args[:3])
    opts = json.loads(args[3]) if len(args) >= 4 else {}
    started = time.monotonic()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_glb))
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        raise RuntimeError(f"No mesh objects imported from {in_glb}")
    unique = _one_object_per_mesh(meshes)
    for ob in unique:
        _prepare_uv_layer(ob.data)

    atlas = int(opts.get("atlasSize", 2048))
    if opts.get("repackOnly"):
        studio_uv.pack_objects(unique, atlas_size=atlas, margin_px=opts.get("marginPx"))
        unwrap = {"repacked": True}
    else:
        unwrap = studio_uv.unwrap_objects(unique, crease_deg=float(opts.get("creaseDeg", 43.0)),
                                          atlas_size=atlas, margin_px=opts.get("marginPx"))

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=False,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_extras=True,
        export_materials="EXPORT",
        export_yup=True,
    )

    report = {
        "unwrap": unwrap,
        "atlasSize": atlas,
        "objects": _uv_report(meshes),
        "seconds": round(time.monotonic() - started, 2),
        "glbBytes": out_glb.stat().st_size,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("UNWRAP_OK:", json.dumps({"objects": len(meshes), "seconds": report["seconds"]}))


if __name__ == "__main__":
    main()
