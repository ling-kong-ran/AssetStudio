"""Convert common local 3D model formats into GLB via headless Blender."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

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
print("MODEL_IMPORT_OK", flush=True)
"""


def is_glb_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) == b"glTF"
    except OSError:
        return False


def convert_model_to_glb(src_path: Path, out_glb: Path, *, store: Store | Any = None) -> Path:
    """Convert a non-GLB 3D file to GLB using headless Blender."""
    from .production import ProductionError, find_blender_executable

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
        blender = find_blender_executable(store=store)
    except ProductionError as exc:
        raise Problem(
            422,
            tr(
                "导入 {ext} 需要本机安装 Blender 自动转为 GLB，请在「设置 → 运行环境」配置 Blender 或先转为 GLB 后导入",
                ext=ext.upper(),
            ),
        ) from exc

    stage_dir = store.stage if store is not None and hasattr(store, "stage") else out_glb.parent
    with tempfile.TemporaryDirectory(prefix="as_import_", dir=stage_dir) as tmp_str:
        tmp = Path(tmp_str)
        script_path = tmp / "convert_model.py"
        cfg_path = tmp / "cfg.json"
        script_path.write_text(_BLENDER_CONVERT_MODEL_SCRIPT, encoding="utf-8")
        cfg_path.write_text(
            json.dumps({"srcPath": str(src_path), "outPath": str(out_glb)}),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [
                    str(blender),
                    "--background",
                    "--factory-startup",
                    "--python",
                    str(script_path),
                    "--",
                    str(cfg_path),
                ],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise Problem(504, tr("模型格式转换超时，请检查文件体积或先在外部转为 GLB 后导入")) from exc

        if proc.returncode != 0 or not out_glb.is_file() or out_glb.stat().st_size == 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise Problem(
                422,
                tr("转换 {ext} 模型失败：{detail}", ext=ext.upper(), detail=tail or f"exit {proc.returncode}"),
            )
    return out_glb
