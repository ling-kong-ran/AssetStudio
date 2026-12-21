"""Exercise both Blender runners against exported GLBs, including shared material and linked geometry."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess

import pytest

from core_daemon.production import ProductionError, find_blender_executable

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = ("blender_mcp_runner.py", "blender_session_runner.py")
MODEL = """
import bpy
from math import radians
mat = bpy.data.materials.new('Shared')
mat.use_nodes = True
bpy.ops.mesh.primitive_cube_add(size=0.5)
left = bpy.context.object
left.name = 'Panel_L'
left.data.materials.append(mat)
right = left.copy()
right.name = 'Panel_R'
bpy.context.scene.collection.objects.link(right)
left.location = (-1, 0.5, 0.25)
right.location = (1, 0.5, 0.25)
"""
ASSEMBLY = """
root = bpy.data.objects.new("Carrier", None)
bpy.context.scene.collection.objects.link(root)
root.location = (1, -2, 3)
for part, angle in [(left, 30), (right, -30)]:
    part.parent = root
    part.rotation_euler.z = radians(angle)
    part.scale = (2, 1, 1)
"""


@pytest.mark.parametrize("runner", RUNNERS)
def test_bridge_matches_packaged_runner(runner: str) -> None:
    assert (ROOT / "bridges" / runner).read_text("utf8") == (ROOT / "core_daemon/scripts" / runner).read_text("utf8")


def _run(tmp_path: Path, runner: str, model: str, **options) -> tuple[dict, dict]:
    try:
        blender = find_blender_executable()
    except ProductionError as exc:
        pytest.skip(str(exc))
    if not blender:
        pytest.skip("Blender unavailable")
    script, glb, meta = (tmp_path / name for name in ("model.py", "asset.glb", "meta.json"))
    script.write_text(model, encoding="utf8")
    options.update(render_4view=False, ao_resolution=512, ao_samples=12)
    if runner == RUNNERS[0]:
        args = [script, glb, meta, json.dumps(options)]
    else:
        req = tmp_path / "request.json"
        options.update(op="bake_export", script_path=str(script), out_glb=str(glb), tiles_dir=str(tmp_path))
        req.write_text(json.dumps(options), encoding="utf8")
        args = [tmp_path / "scene.blend", req, meta]
    res = subprocess.run(
        [str(blender), "-b", "-t", "4", "--factory-startup", "--python-exit-code", "1",
         "--python", str(ROOT / "core_daemon/scripts" / runner), "--", *map(str, args)],
        cwd=tmp_path, capture_output=True, timeout=150, encoding="utf8", errors="replace",
    )
    assert res.returncode == 0, res.stdout[-2400:] + res.stderr[-1000:]
    blob = glb.read_bytes()
    assert blob[:4] == b"glTF"
    length = struct.unpack_from("<I", blob, 12)[0]
    return json.loads(meta.read_text("utf8")), json.loads(blob[20 : 20 + length])


@pytest.mark.parametrize("runner", RUNNERS)
def test_preserves_pivots_during_atlas_bake(tmp_path: Path, runner: str) -> None:
    meta, gltf = _run(tmp_path, runner, MODEL + ASSEMBLY, preserve_parts=True)
    assert meta["preserveParts"] is True
    assert sorted(meta["partNames"]) == ["Panel_L", "Panel_R"]
    assert meta["triangles"] == 24
    assert meta["aoBaked"] and meta["pbrBaked"], meta.get("aoError")
    assert meta["bakedMaterialCount"] == 1
    assert len(gltf["images"]) >= 2
    assert all("bufferView" in img for img in gltf["images"])
    root = next(n for n in gltf["nodes"] if n["name"] == "Carrier")
    assert root["translation"] == pytest.approx([1, 3, 2])
    children = {gltf["nodes"][i]["name"]: gltf["nodes"][i] for i in root["children"]}
    assert set(children) == {"Panel_L", "Panel_R"}
    for name, sign in [("Panel_L", -1), ("Panel_R", 1)]:
        part = children[name]
        assert part["translation"] == pytest.approx([sign, 0.25, -0.5])
        assert part["scale"] == pytest.approx([2, 1, 1])
        assert part["rotation"] == pytest.approx([0, -sign * math.sin(math.pi / 12), 0, math.cos(math.pi / 12)])
        prim, = gltf["meshes"][part["mesh"]]["primitives"]
        pbr = gltf["materials"][prim["material"]]["pbrMetallicRoughness"]
        uv_index = pbr["baseColorTexture"].get("texCoord", 0)
        assert f"TEXCOORD_{uv_index}" in prim["attributes"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_legacy_material_merge_is_default(tmp_path: Path, runner: str) -> None:
    meta, gltf = _run(tmp_path, runner, MODEL, bake_ao=False, bake_pbr=False)
    assert meta["preserveParts"] is False
    assert [n["name"] for n in gltf["nodes"] if "mesh" in n] == ["Part_Shared"]
