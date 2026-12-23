"""Blender bridge: run Stages 1-4 of the Standard Material Process on an imported mesh/GLB for delivery."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import studio_bakes  # noqa: E402
import studio_materials  # noqa: E402


def _argv() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def main() -> None:
    args = _argv()
    if len(args) < 3:
        raise SystemExit(
            "Usage: blender_material_process.py -- <in_glb> <out_glb> <meta_json> [options_json]"
        )
    in_glb = Path(args[0]).resolve()
    out_glb = Path(args[1]).resolve()
    meta_json = Path(args[2]).resolve()
    opts = json.loads(args[3]) if len(args) >= 4 else {}

    t0 = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if in_glb.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(in_glb))
    else:
        bpy.ops.import_scene.gltf(filepath=str(in_glb))
    bpy.context.view_layer.update()

    objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not objs:
        raise RuntimeError(f"No mesh objects imported from {in_glb}")

    try:
        report = studio_materials.apply_material_process(
            objs,
            budget=opts.get("budget"),
            materials=opts.get("materials"),
            auto_unwrap=bool(opts.get("autoUnwrap", True)),
            crease_deg=float(opts.get("creaseDeg", 43.0)),
            ao_samples=int(opts.get("aoSamples", 8)),
            thickness_samples=int(opts.get("thicknessSamples", 4)),
            bevel_samples=int(opts.get("bevelSamples", 4)),
        )
    except studio_bakes.ReadyCheckError as exc:
        if exc.report.get("uvBlockers"):
            # Another unwrap solves this one, not another material: the caller reads which it is from the code.
            print("ASTUDIO_RESULT " + json.dumps({"error": str(exc), "code": "UV_INVALID"}), flush=True)
        raise

    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_extras=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )

    meta = {
        **report,
        "bakeSeconds": round(time.monotonic() - t0, 2),
        "glbBytes": out_glb.stat().st_size,
    }
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
