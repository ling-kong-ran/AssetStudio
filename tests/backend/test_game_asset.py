import asyncio
from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from core_daemon.delivery_audit import _Mapping, _stretched_area
from core_daemon.game_asset import build_game_asset, _decision, _score
from core_daemon.local_detail import transverse_bands, detail_grid, band_height, longitudinal_zones
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store, Problem


def _inputs(folder):
    views = {}
    for view, width, height in (("front", 64, 84), ("right", 48, 84), ("top", 64, 48)):
        rgb = np.zeros((112, 112, 4), np.uint8)
        rgb[10 : 10 + height, 10 : 10 + width] = (65, 118, 155, 255)
        rgb[12 : 10 + height : 11, 10 : 10 + width] = (41, 93, 117, 255)
        path = folder / (view + ".png")
        Image.fromarray(rgb).save(path)
        views[view] = str(path)
    return views


def _call(store, **params):
    tool = create_compact_mcp(store)
    result = asyncio.run(tool.call_tool("model_3d", {"action": "build_game_asset", "params": params}))
    return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)


def test_game_roundtrip_single_publish_and_exact_master(tmp_path):
    store = Store(tmp_path / "store")
    reply = _call(
        store,
        views=_inputs(tmp_path),
        resolution=32,
        method="visual_hull",
        budget=2400,
        material_plan={"metallic": 0.0, "roughness": 0.6},
    )
    assert reply["ok"], reply
    data = reply["data"]
    folder = Path(data["reportPath"]).parent
    report = json.loads((folder / "report.json").read_text(encoding="utf8"))
    picked = report["passes"][data["selectedPass"] - 1]
    assert len(report["passes"]) == 3
    assert picked["accepted"] and picked["score"] >= report["passes"][0]["score"]
    assert report["scoring"]["heldOutUsedForSelection"] is False
    for item in report["passes"]:
        assert item["score"] == _score(item["scores"])
        assert (folder / item["quality"]["renders"]["front"]["error"]).is_file()
    assert Path(data["renders"]["top"]["clay"]).exists()
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM revisions").fetchone()[0] == 1
    assert not list(store.stage.iterdir())
    engine = store.asset_path(data["asset"]["id"]).read_bytes()
    assert Path(data["path"]).read_bytes() == engine
    with ZipFile(data["bundlePath"]) as project:
        assert project.read("lod0.glb") == engine
        assert "project.godot" in project.namelist()
        assert json.loads(project.read("colliders.json"))["colliders"][0]["points"]
        for entry in data["lods"]:
            assert hashlib.sha256(project.read(entry["file"])).hexdigest() == entry["sha256"]
    derivative = build_game_asset(store, asset_id=data["asset"]["id"], category="medium_prop")
    assert len(derivative["passes"]) == 1 and derivative["method"] == "byte_copy"
    assert Path(derivative["masterPath"]).read_bytes() == engine
    assert derivative["scores"]["structure"] is None
    assert derivative["asset"]["parentRevision"] == data["asset"]["revisionId"]


def test_existing_flat_named_glb_includes_editor_importers(tmp_path):
    from core_daemon.motion_edit import _load_glb, _dump_glb

    store = Store(tmp_path / "store")
    generated = build_game_asset(
        store,
        views=_inputs(tmp_path),
        resolution=32,
        method="visual_hull",
        budget=2400,
        max_passes=1,
        material_plan={"metallic": 0.0, "roughness": 0.6},
    )
    doc = _load_glb(Path(generated["path"]))
    assert len(doc.gltf["nodes"]) == 1
    doc.gltf["nodes"][0]["name"] = "Outer_1"
    file = tmp_path / "independent.glb"
    file.write_bytes(_dump_glb(doc))
    data = build_game_asset(store, source_glb_path=str(file), budget=2400)
    with ZipFile(data["engineBundlePath"]) as archive:
        assert archive.read("Model/lod0.glb") == file.read_bytes()
        assert "Unreal/import_parts.py" in archive.namelist()
        assert "Unity/Assets/Editor/AssetStudioPrefab.cs" in archive.namelist()
    doc.gltf["nodes"][0]["rotation"] = [0, 0, 0, 1]
    file.write_bytes(_dump_glb(doc))
    rotated = build_game_asset(store, source_glb_path=str(file), budget=2400)
    assert not rotated["engineBundlePath"]
    assert Path(rotated["bundlePath"]).exists()


def test_invalid_and_unachievable_requests_do_not_publish(tmp_path):
    store = Store(tmp_path / "store")
    views = _inputs(tmp_path)
    for params in (
        dict(max_passes=True),
        dict(max_passes=4),
        dict(budget=1, max_passes=1),
        dict(budget=-1),
        dict(source_glb_path="a.glb"),
        dict(platform="unsupported"),
    ):
        with pytest.raises(Problem) as error:
            build_game_asset(store, views=views, resolution=32, **params)
        assert error.value.status == 422
    assert not _call(store, views=views, unknown_option="foo")["ok"]
    assert not list(store.stage.iterdir())
    assert not list(store.objects.glob("*.glb"))
    assert not list(store.exports.rglob("report.json"))


def test_guard_ignores_held_out_and_blocks_loss_of_evidence():
    scores = dict(structure=90, detail=55, surface=85, texture=79, material=100, engine=100)
    row = dict(
        scores=scores,
        score=_score(scores),
        method="visual_hull",
        parts=["one"],
        topOrientation="y_horiz",
        topFlip=[False, False],
        perViewIoU={"top": 82},
    )
    new = deepcopy(row)
    new["heldOut"] = {"silhouetteIoU": 100}
    assert not _decision(new, row)[0]
    new["scores"]["detail"] += 10
    new["score"] = _score(new["scores"])
    assert _decision(new, row)[0]
    new["perViewIoU"]["top"] = 78
    assert _decision(new, row) == (False, "regressed_top")
    new["perViewIoU"]["top"] = 82
    new["scores"]["texture"] = None
    assert _decision(new, row) == (False, "incomparable_texture")
    new["scores"]["texture"] = 73
    assert _decision(new, row) == (False, "regressed_texture")


def test_band_needs_shoulder_evidence_and_stable_sampling():
    top = np.full((120, 256, 3), 120, np.uint8)
    radius = np.full(256, 0.39)
    span = (0.08, 0.94)
    top[:, 90] = top[:, 104] = 60
    assert not transverse_bands(top, radius, span)
    top[40:60, 92] = top[40:60, 102] = 175
    assert not transverse_bands(top, radius, span)
    top[:, 92] = top[:, 102] = 175
    bands = transverse_bands(top, radius, span)
    assert len(bands) == 1
    grid = np.linspace(0, 1, 80)
    refined = detail_grid(grid, bands, [(0.6, 0.75)])
    assert np.all(np.diff(refined) > 0) and np.isin(grid, refined).all()
    assert band_height(97 / 256, bands) == 1 and band_height(0.75, bands) == 0
    zones = longitudinal_zones([{"view": "top", "bbox01": [0.32, 0.5, 0.44, 0.61]}], True, (True, False))
    assert zones[0] == pytest.approx((0.545, 0.695))


def test_uv_stretch_uses_actual_image_aspect_and_texture_transform():
    faces = np.array([[0, 1, 2]])
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mapping = _Mapping(uv, np.array([False]), [1, 1], [0, 0], 0.0)
    area = np.ones(1)
    assert _stretched_area(pts, faces, area, mapping, (128, 64)) == 0
    assert _stretched_area(pts, faces, area, mapping, (32, 128)) == 1
    assert _stretched_area(pts, faces, area, mapping._replace(scale=[8, 1]), (32, 128)) == 0
    assert _stretched_area(pts, faces, area, mapping._replace(rotation=np.pi / 2), (32, 128)) == 0
