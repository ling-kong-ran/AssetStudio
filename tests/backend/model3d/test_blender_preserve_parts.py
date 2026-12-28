"""Exercise both Blender runners against exported GLBs, including shared material and linked geometry."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import pytest
from places import ROOT

from core_daemon import blender

pytestmark = pytest.mark.blender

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


def _run(tmp_path: Path, runner: str, model: str, **options) -> tuple[dict, dict]:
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
    blender.run(ROOT / "core_daemon/scripts" / runner, args, cwd=tmp_path, what="build", timeout=150)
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


@pytest.mark.parametrize("defer", [False, True])
def test_geometry_for_unwrap_keeps_connected_faces_and_separate_coincident_shells(tmp_path, defer):
    code = """
import bpy
points = [(x, y, 0) for y in range(2) for x in range(3)]
faces = [(0,1,4,3), (1,2,5,4)]
mesh = bpy.data.meshes.new("Surfaces")
mesh.from_pydata(points*2, [], faces + [tuple(i+6 for i in face) for face in faces])
obj = bpy.data.objects.new("Sheets", mesh)
bpy.context.scene.collection.objects.link(obj)
bpy.ops.mesh.primitive_plane_add(size=1, location=(0,0,1))
mapped = bpy.context.object
mapped.name = 'Mapped'
mapped.data.uv_layers.new(name='Second', do_init=True)
"""
    kwargs = {"defer_uv": True} if defer else {}
    _, doc = _run(tmp_path, RUNNERS[0], code, preserve_parts=True, bake_ao=False, bake_pbr=False, **kwargs)
    attrs = {node["name"]: doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]
             for node in doc["nodes"] if "mesh" in node}
    assert {"TEXCOORD_0", "TEXCOORD_1"} <= attrs["Mapped"].keys()
    sheets = attrs["Sheets"]
    vertices = doc["accessors"][sheets["POSITION"]]["count"]
    if not defer:
        assert "TEXCOORD_0" in sheets and vertices == 16
        return
    assert "TEXCOORD_0" not in sheets and "TANGENT" not in sheets and vertices == 12
    glb, report = tmp_path / "unwrap.glb", tmp_path / "unwrap.json"
    blender.run(ROOT / "core_daemon/scripts/blender_unwrap.py",
                [tmp_path / "asset.glb", glb, report, json.dumps({"atlasSize": 128})],
                cwd=tmp_path, what="unwrap", timeout=150)
    assert json.loads(report.read_bytes())["unwrap"]["flatIslands"] == 3
    from core_daemon.workflow.model3d import packed_uv

    assert packed_uv.check(glb, 128, generated=True)["faces"] == 10
