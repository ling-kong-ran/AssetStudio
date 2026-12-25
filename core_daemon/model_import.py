"""Convert common local 3D model formats into GLB via headless Blender."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import blender
from .i18n import tr
from .store import Problem, Store

DIRECT_MODEL_EXTS: frozenset[str] = frozenset({".glb"})
CONVERTIBLE_MODEL_EXTS: frozenset[str] = frozenset({
    ".gltf",
    ".fbx",
    ".obj",
    ".stl",
    ".ply",
    ".usd",
    ".usda",
    ".usdc",
    ".usdz",
    ".dae",
    ".blend",
})
SUPPORTED_MODEL_EXTS: frozenset[str] = DIRECT_MODEL_EXTS | CONVERTIBLE_MODEL_EXTS

_BLENDER_CONVERT_MODEL_SCRIPT = r"""
import json
import sys
from pathlib import Path
import bpy

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
src = Path(cfg["srcPath"])
out = Path(cfg["outPath"])
ext = src.suffix.lower()

if ext == ".blend":
    bpy.ops.wm.open_mainfile(filepath=str(src))
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(src), automatic_bone_orientation=True)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(src))
        else:
            bpy.ops.import_scene.obj(filepath=str(src))
    elif ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(src))
        else:
            bpy.ops.import_mesh.stl(filepath=str(src))
    elif ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=str(src))
        else:
            bpy.ops.import_mesh.ply(filepath=str(src))
    elif ext in (".usd", ".usda", ".usdc", ".usdz"):
        bpy.ops.wm.usd_import(filepath=str(src))
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=str(src))
    else:
        raise RuntimeError(f"Unsupported 3D model format: {ext}")

mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
if not mesh_objs:
    raise RuntimeError("Imported file contains no mesh geometry")

bpy.ops.export_scene.gltf(
    filepath=str(out),
    export_format="GLB",
    export_materials="EXPORT",
    export_texcoords=True,
    export_normals=True,
    export_skins=True,
    export_animations=True,
)
"""


def is_glb_magic(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(4) == b"glTF"


def convert_model_to_glb(src_path: Path, out_glb: Path, *, store: Store | Any = None) -> Path:
    """Convert a non-GLB 3D file to GLB using headless Blender."""
    ext = src_path.suffix.lower()
    if ext not in CONVERTIBLE_MODEL_EXTS:
        raise Problem(
            422,
            tr(
                "不支持的模型格式 {ext}，支持 GLB / GLTF / FBX / OBJ / STL / PLY / USD / USDZ / DAE / BLEND",
                ext=ext or "(unknown)",
            ),
        )
    try:
        blender.run_source(
            _BLENDER_CONVERT_MODEL_SCRIPT,
            {"srcPath": str(src_path), "outPath": str(out_glb)},
            cwd=store.stage if store is not None else out_glb.parent,
            what=tr("转换 {ext} 模型", ext=ext.upper()),
            writes=[out_glb],
            timeout=blender.time_for(src_path, base=180),
            store=store,
        )
    except blender.NotInstalled as exc:
        raise Problem(
            422,
            tr(
                "导入 {ext} 需要本机安装 Blender 自动转为 GLB，请在「设置 → 运行环境」配置 Blender 或先转为 GLB 后导入",
                ext=ext.upper(),
            ),
        ) from exc
    except blender.TimedOut as exc:
        raise Problem(504, tr("模型格式转换超时，请检查文件体积或先在外部转为 GLB 后导入")) from exc
    except blender.BlenderError as exc:
        raise Problem(422, exc.user_message) from exc
    return out_glb
