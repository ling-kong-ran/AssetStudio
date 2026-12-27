"""Game-ready delivery in a real Blender: budget, quad retopology, LODs, colliders and the re-imported formats."""
from __future__ import annotations

import ast
import asyncio
import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import blender, deliver, materials_apart
from core_daemon.deliver import compute_texture_size, deliver_session
from core_daemon.i18n import use_locale
from core_daemon.materials_apart import image_of
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.edits import _read_image_bytes, read_glb, read_glb_bytes, write_glb_bytes
from glb_fixture import read_accessor
from joint_fixtures import trolley
from places import ROOT
from worn_model import placed_glb, worn_glb

CHINESE = re.compile(r"[\u3400-\u9fff]")


def test_what_the_script_in_blender_tells_is_said_in_the_language_of_the_person() -> None:
    script = (ROOT / "bridges/blender_deliver.py").read_text(encoding="utf-8")
    assert not CHINESE.search(script)
    sent = {call.args[0].value: {part.arg: 7 for part in call.keywords} for call in ast.walk(ast.parse(script)) if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "told"}
    assert sent.keys() == deliver.TOLD.keys()
    with use_locale("en"):
        for name, values in sent.items():
            said, = deliver.told([[name, values]])
            assert said.count("7") >= len(values) and not CHINESE.search(said), said


@pytest.mark.parametrize("longest, density, ceiling, size", [
    (0.85, 1024, 4096, 1024),  # 870.4 pixels go to the nearest power of two
    (8.0, 1024, 4096, 4096),
    (8.0, 512, 512, 512),
    (0.05, 1024, 4096, 256),
])
def test_texture_size_is_a_power_of_two_between_256_and_the_ceiling(longest, density, ceiling, size) -> None:
    assert compute_texture_size(longest, density, ceiling) == size


@pytest.mark.blender
def test_deliver_fails_when_quadriflow_cannot_solve(monkeypatch, tmp_path: Path) -> None:
    """No silent switch to another remesher: if every Quadriflow attempt fails, deliver fails and says why."""
    real = blender.run

    def _fail_quadriflow(script: Path, *args, **kwargs):
        if script.name == "blender_refine.py":
            raise blender.BlenderError("Quadriflow failed to solve")
        return real(script, *args, **kwargs)

    monkeypatch.setattr(blender, "run", _fail_quadriflow)
    store = Store(tmp_path / "data")
    with pytest.raises(Problem) as exc:
        deliver_session(store, "m5_qf_fail", source_path=trolley(tmp_path / "trolley.glb"), category="large_prop",
                        platform="pc", formats=["glb"], target_length=0.85)
    assert exc.value.status == 500
    msg = str(exc.value)
    assert "Quadriflow 四边面重拓扑全部失败" in msg and "第3次" in msg
    assert not list((store.root / "deliverables").glob("*/*.glb"))


@pytest.mark.blender
def test_deliver_all_formats_and_engine_presets(tmp_path: Path) -> None:
    """Every engine and format of a multi-part prop, on the free plan: no format or engine is locked (docs/PRICING.md)."""
    source = trolley(tmp_path / "trolley.glb")
    store = Store(tmp_path / "data")
    tool = create_compact_mcp(store)._tool_manager.get_tool("model_3d")
    res = asyncio.run(tool.fn(action="blender_session", params={
        "session_id": "m5_gen_deliver", "op": "deliver", "base_glb_path": str(source), "name": "GenDeliverTest",
        "category": "large_prop", "platform": "pc", "engines": ["generic", "unreal", "unity", "godot"],
        "formats": ["glb", "fbx", "obj", "usd", "blend"], "collision": True, "target_length": 0.85}))
    assert res["ok"] is True, res
    data = res["data"]
    assert data["ok"] is True
    assert data["assetId"]

    lod0 = data["lod0"]
    assert lod0["quadRatio"] >= 0.99, f"Expected LOD0 quadRatio >= 0.99, got {lod0}"
    assert data["retopo"]["triggered"] is True
    assert all("error" not in a for a in data["retopo"]["attempts"][-1:])  # solved by Quadriflow
    assert lod0["longest"] == pytest.approx(0.85, rel=0.005)
    # Within budget OR explicitly reported with overBudgetPct + reason
    budget_max = data["budget"]["maxTriangles"]
    if lod0["triangles"] > budget_max:
        assert data["overBudgetPct"] > 0
        assert data["overBudgetReason"]

    files = data["files"]
    assert len(files) == 4 * 5  # 4 engines x 5 formats
    by_key = {(f["engine"], f["format"]): f for f in files}

    for (eng, fmt), item in by_key.items():
        assert item["passed"] is True, f"{eng}/{fmt} failed: {item}"
        assert item["path"] and Path(item["path"]).is_file()
        assert item["check"]["passed"] is True
        if fmt == "obj" or eng == "godot":
            assert item["lodCount"] == 1
        else:
            assert item["lodCount"] == 4

    # Unreal FBX preserves LodGroup custom property
    ue_fbx = by_key[("unreal", "fbx")]
    assert ue_fbx["check"]["hasLodGroup"] is True
    assert ue_fbx["colliderCount"] >= 1

    # Verify Unreal DirectX normal G-channel is exact inverse (255 - G) of generic OpenGL normal
    gen_nrm_p = Path(by_key[("generic", "glb")]["textures"]["normal"])
    ue_nrm_p = Path(by_key[("unreal", "fbx")]["textures"]["normal_dx"])
    gen_nrm = np.asarray(Image.open(gen_nrm_p).convert("RGB"))
    ue_nrm = np.asarray(Image.open(ue_nrm_p).convert("RGB"))
    assert gen_nrm.shape == ue_nrm.shape
    assert np.array_equal(ue_nrm[:, :, 0], gen_nrm[:, :, 0])
    assert np.array_equal(ue_nrm[:, :, 1], 255 - gen_nrm[:, :, 1])
    assert np.array_equal(ue_nrm[:, :, 2], gen_nrm[:, :, 2])

    # Verify Unity MetallicSmoothness RGBA channels (A == 255 - Roughness)
    gen_rough = np.asarray(Image.open(by_key[("generic", "glb")]["textures"]["roughness"]).convert("L"))
    unity_ms = np.asarray(Image.open(by_key[("unity", "fbx")]["textures"]["metallic_smoothness"]).convert("RGBA"))
    assert np.array_equal(unity_ms[:, :, 3], 255 - gen_rough)

    # A GLB has the normals of OpenGL for every engine: the importer of Unreal turns them round itself.
    assert all(Path(by_key[(eng, "glb")]["textures"]["normal"]).read_bytes() == gen_nrm_p.read_bytes() for eng in ("unreal", "unity", "godot"))
    glb = read_glb(Path(by_key[("unreal", "glb")]["path"]))
    green = np.asarray(Image.open(io.BytesIO(bytes(_read_image_bytes(glb, image_of(glb.gltf["textures"][glb.gltf["materials"][0]["normalTexture"]["index"]]))))).convert("RGB"))[:, :, 1]
    assert np.array_equal(green, gen_nrm[:, :, 1])

    # Every file says which material of the stored model each of its own is, and the FBX for Unity has them beside it.
    stored = {row["name"] for row in read_glb(store.asset_path(data["assetId"])).gltf["materials"]}
    operation = store.operation(data["assetId"])
    assert all(row["materials"] and set(row["materials"].values()) <= stored for row in operation["files"])
    fbx = Path(by_key[("unity", "fbx")]["path"])
    told = Path(f"{fbx}.meta").read_text(encoding="utf-8")
    owns = next(row["materials"] for row in operation["files"] if (row["engine"], row["format"]) == ("unity", "fbx"))
    for own in owns:
        guid = re.search(rf'name: "{re.escape(own)}"\n +second: {{fileID: 2100000, guid: (\w{{32}}), type: 2}}', told)[1]
        meta = next(file for file in (fbx.parent / "Materials").glob("*.mat.meta") if guid in file.read_text(encoding="utf-8"))
        assert "_BumpMap" in meta.with_suffix("").read_text(encoding="utf-8")


def _looks(path: Path, *, apart: bool = True) -> list[tuple]:
    """What each material of a GLB shows on average: the way it is seen through, its sides, whether light falls on it, its colour with
    alpha, roughness, metal and glow in 255 steps, and the colours of its points. `apart`: whether the file can hold all of that."""
    doc = materials_apart.opened(path)
    rows, dyes = doc.gltf["materials"], {}

    def mean(use, factor=(1, 1, 1, 1), *, light=True) -> np.ndarray:
        """The picture times the factor; `light`: colours are multiplied as light."""
        parts = np.ones((1, 4))
        if use:
            picture = Image.open(io.BytesIO(materials_apart.picture(doc, image_of(doc.gltf["textures"][use["index"]]), "it")[0]))
            parts = np.asarray(picture.convert("RGBA")).reshape(-1, 4) / 255
        if light:
            seen = np.where(parts[:, :3] <= .04045, parts[:, :3] / 12.92, ((parts[:, :3] + .055) / 1.055) ** 2.4) * factor[:3]
            colors = np.where(seen <= .0031308, seen * 12.92, 1.055 * np.maximum(seen, .0031308) ** (1 / 2.4) - .055)
            parts = np.concatenate([colors, parts[:, 3:] * factor[3]], axis=1)
        else:
            parts = parts * factor
        return parts.mean(axis=0) * 255

    for part in (part for mesh in doc.gltf["meshes"] for part in mesh["primitives"]):
        if "COLOR_0" in part["attributes"]:
            points = read_accessor(doc.gltf, bytes(doc.bin_data), part["attributes"]["COLOR_0"]).astype(float)
            points /= {5121: 255, 5123: 65535}.get(doc.gltf["accessors"][part["attributes"]["COLOR_0"]]["componentType"], 1)
            dyes.setdefault(part["material"], []).append(np.ptp(points[:, :3], axis=0).max() > .5)
    found = []
    for index, row in enumerate(rows):
        surface = row.get("pbrMetallicRoughness", {})
        color = mean(surface.get("baseColorTexture"), surface.get("baseColorFactor", (1, 1, 1, 1)))
        rough = mean(surface.get("metallicRoughnessTexture"), (1, surface.get("roughnessFactor", 1), surface.get("metallicFactor", 1), 1), light=False)[1:3]
        glow = mean(row.get("emissiveTexture"), (*row.get("emissiveFactor", (0, 0, 0)), 1))[:3]
        kinds = (row.get("alphaMode", "OPAQUE"), round(row.get("alphaCutoff", .5), 3) if row.get("alphaMode") == "MASK" else None, row.get("doubleSided", False), any(dyes.get(index, [])),
                 "KHR_materials_unlit" in row.get("extensions", {}))
        found.append((kinds if apart else ("holes" if row.get("alphaMode", "OPAQUE") != "OPAQUE" else "whole",), np.concatenate([color, rough, glow])))
    return found


def _inside_out(path: Path) -> list[str]:
    """The materials on shapes whose faces look inwards, or away from their normals."""
    gltf, data = (doc := read_glb(path)).gltf, bytes(doc.bin_data)
    wrong = []
    for part in (part for mesh in gltf["meshes"] for part in mesh["primitives"]):
        points, normals = (read_accessor(gltf, data, part["attributes"][key]).astype(float) for key in ("POSITION", "NORMAL"))
        corners = read_accessor(gltf, data, part["indices"]).reshape(-1, 3)
        a, b, c = (points[corners[:, at]] - points[corners].mean(axis=(0, 1)) for at in range(3))
        faces = np.cross(b - a, c - a)
        agree = ((faces * normals[corners].mean(axis=1)).sum(axis=1) >= -1e-9).mean()
        if (a * np.cross(b, c)).sum() < -1e-6 or agree < .9:
            wrong.append(gltf["materials"][part["material"]]["name"])
    return wrong


@pytest.mark.blender
def test_every_material_is_delivered_as_it_looks(monkeypatch, tmp_path: Path) -> None:
    """Eleven materials with and without pictures: cut-outs, glass, sides, factors, glow, no light and the colours of points reach every
    file, and none is melted into another; a mirrored part is not inside out. The FBX is read back by Blender; it has no words for
    sides, cut-offs and what no light falls on, but the colours are there."""
    budget = deliver.resolve_budget
    monkeypatch.setattr(deliver, "resolve_budget", lambda *args, **more: {**budget(*args, **more), "quadRatioMin": 0})  # its faces are not the point
    source = read_glb_bytes(worn_glb())
    for node in source.gltf["nodes"]:
        if node["name"] in ("Painted Ball", "Glass Ball"):
            node["scale"] = [-1, 1, 1]
    leaf = next(mesh for mesh in source.gltf["meshes"] if mesh["name"] == "Leaf Pane")["primitives"][0]
    source.gltf["scenes"][0]["nodes"].append(len(source.gltf["nodes"]))
    source.gltf["nodes"].append({"name": "Sign", "mesh": len(source.gltf["meshes"]), "translation": [0, 0, .2]})
    source.gltf["meshes"].append({"name": "Sign", "primitives": [{**leaf, "material": len(source.gltf["materials"])}]})
    source.gltf["materials"].append({"name": "Sign", "alphaMode": "MASK", "extensions": {"KHR_materials_unlit": {}}, "pbrMetallicRoughness": {
        "baseColorTexture": {"index": 5}, "baseColorFactor": [.3, 1, .6, .9], "metallicFactor": 0, "roughnessFactor": .9}})
    source.gltf["extensionsUsed"].append("KHR_materials_unlit")
    (tmp_path / "worn.glb").write_bytes(write_glb_bytes(source))
    with use_locale("en"):
        done = deliver_session(Store(tmp_path / "data"), "worn", source_path=tmp_path / "worn.glb", category="large_prop", platform="pc", engines=["unity", "unreal"], formats=["glb", "fbx"],
                               collision=False, name="worn")
    assert any("ambient occlusion" in line for line in done["notices"]) and not any(CHINESE.search(line) for line in done["notices"])
    assert any("FBX" in line and "KHR_materials_unlit" in line for line in done["notices"]), "nobody was told what the FBX cannot hold"
    files = {(row["engine"], row["format"]): Path(row["path"]) for row in done["files"]}
    read_back = """import bpy, json, sys
for fbx, glb in json.load(open(sys.argv[-1], encoding="utf-8")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx)
    bpy.ops.export_scene.gltf(filepath=glb)"""
    pairs = [(str(files[engine, "fbx"]), str(tmp_path / f"{engine}.glb")) for engine in ("unity", "unreal")]
    blender.run_source(read_back, pairs, cwd=tmp_path, what="read back", writes=[Path(glb) for _, glb in pairs])
    for path, apart in ((files["unity", "glb"], True), (files["unreal", "glb"], True), (tmp_path / "unity.glb", False), (tmp_path / "unreal.glb", False)):
        wanted, found = _looks(tmp_path / "worn.glb", apart=apart), _looks(path, apart=apart)
        assert not _inside_out(path)
        same = [[kinds == own and np.abs(look - mine).max() < 3 for own, mine in found] for kinds, look in wanted]
        assert len(found) == len(wanted) == 11 and all(sum(row) == 1 for row in same), (path.name, [one for one, row in zip(wanted, same) if sum(row) != 1], found)


@pytest.mark.blender
def test_pictures_lie_as_they_did(monkeypatch, tmp_path: Path) -> None:
    """Panes whose pictures lie each in its own way: moved, turned, with another scale or on another UV set. The levels with less detail
    lose some of them, which is no loss of pictures."""
    budget = deliver.resolve_budget
    monkeypatch.setattr(deliver, "resolve_budget", lambda *args, **more: {**budget(*args, **more), "quadRatioMin": 0})
    (tmp_path / "placed.glb").write_bytes(placed_glb(worked_in=False))
    done = deliver_session(Store(tmp_path / "data"), "placed", source_path=tmp_path / "placed.glb", category="large_prop", platform="pc", engines=["unreal"], formats=["glb"], collision=False, name="placed")
    wanted, found = (read_glb(path).gltf["materials"] for path in (tmp_path / "placed.glb", Path(done["files"][0]["path"])))
    assert len(wanted) == len(found)
    for was, now in zip(wanted, found):
        lie = {key: materials_apart.lies(use) for key, use in materials_apart.shown(now)}
        for key, use in materials_apart.shown(was):
            for one, other in zip(lie[key], materials_apart.lies(use)):
                assert one == pytest.approx(other, abs=1e-5), (was["name"], key)
