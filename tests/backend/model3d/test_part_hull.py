"""End-to-end orthographic separation and conservative solid fitting."""

import asyncio
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
from component_fixtures import small_uv_pictures

from core_daemon.game_asset import _decision
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.multiview_glb import _VIEWS
from core_daemon.registered_solids import fit_solids
from core_daemon.store import Store


def _model(store, views, **options):
    result = asyncio.run(
        create_compact_mcp(store).call_tool(
            "model_3d",
            {
                "action": "build_game_asset",
                "params": dict(
                    views=views,
                    resolution=40,
                    budget=4000,
                    max_passes=1,
                    material_plan={"metallic": 0.0, "roughness": 0.6},
                    **options,
                ),
            },
        )
    )
    return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)


def _boxes(root, count):
    views = {}
    for view in ("front", "right", "top"):
        rgba = np.zeros((120, 120, 4), dtype=np.uint8)
        if view == "right":
            rgba[22:74, 33:85] = [70, 120, 150, 255]
        else:
            rgba[22:74, 12:58] = [70, 120, 150, 255]
            if count == 2:
                rgba[22:74, 74:106] = [210, 135, 90, 255]
        file = root / (view + ".png")
        Image.fromarray(rgba).save(file)
        views[view] = str(file)
    return views


def test_part_hull_requires_measurable_separation_and_publishes_once(tmp_path, monkeypatch):
    small_uv_pictures(monkeypatch)
    store = Store(tmp_path / "db")
    views = _boxes(tmp_path, 1)
    error = _model(store, views, method="part_hull")
    assert not error["ok"]
    assert not list(store.exports.rglob("report.json"))
    reply = _model(store, _boxes(tmp_path, 2), method="part_hull")
    assert reply["ok"], reply
    data = reply["data"]
    assert data["method"] == "part_hull" and data["colliderCount"] == 2
    report = json.loads(Path(data["reportPath"]).read_text("utf8"))
    components = report["components"]
    assert components == data["components"]
    assert [p["kind"] for p in components] == ["body", "island"]
    assert all(not p["contacts"] for p in components)
    assert all(level["meshCount"] == 2 for level in data["lods"])
    assert report["delivery"]["structure"]["independentPivotCandidates"]
    for assembly in (report["master"]["audit"], report["delivery"]):
        assert assembly["degenerateTriangles"] == assembly["zeroAreaTexturedUVs"] == 0
        for node, component in zip(assembly["nodes"], components):
            assert node["name"] == component["name"]
            assert node["pivot"] == pytest.approx(component["pivotYUp"], abs=1e-6)
    with ZipFile(data["bundlePath"]) as bundle:
        assert b"vertex_color_use_as_albedo = true" in bundle.read("asset.gd")
        assert len(json.loads(bundle.read("colliders.json"))["colliders"]) == 2
    with ZipFile(data["engineBundlePath"]) as archive:
        assert archive.testzip() is None
        assert archive.read("Model/lod0.glb") == Path(data["path"]).read_bytes()
        assert archive.read("Model/colliders.json") == Path(data["colliderPath"]).read_bytes()
        assert b"CheckPivot" in archive.read("Unity/Assets/Editor/AssetStudioPrefab.cs")
        assert b"import_glb_as_blueprint" in archive.read("Unreal/import_parts.py")
        assert report["engineBundle"] == Path(data["engineBundlePath"]).name
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM revisions").fetchone()[0] == 1
    assert not list(store.stage.iterdir())


def test_reassessment_needs_verified_component_list_and_per_view_improvement():
    old = dict(
        method="visual_hull",
        parts=["Body"],
        score=75.0,
        scores={"detail": 50.0},
        topOrientation="x_horiz",
        topFlip=[False, False],
        perViewIoU={"left": 90.0},
    )
    new = dict(
        deepcopy(old),
        method="part_hull",
        parts=["Body", "Block_01"],
        score=79.0,
        scores={"detail": 60.0},
        surfaceFit={"partition": {"applied": True}},
    )
    assert _decision(new, old) == (False, "unverified_partition")
    new["surfaceFit"]["partition"]["components"] = [dict(name=name) for name in new["parts"]]
    assert _decision(new, old) == (True, "improved")
    new["perViewIoU"]["left"] = 88.9
    assert _decision(new, old) == (False, "regressed_left")


def _drawing(labels):
    palette = np.array([[0, 0, 0], [32, 155, 105], [110, 50, 95], [215, 80, 45], [90, 120, 240]], np.uint8)
    images = {}
    masks = {}
    for view in ("front", "right", "top"):
        axis, sign, *_ = _VIEWS[view]
        rays = np.flip(labels, axis) if sign > 0 else labels
        hit = np.argmax(rays > 0, axis=axis, keepdims=True)
        foreground = np.take_along_axis(rays, hit, axis=axis).squeeze(axis)
        images[view] = palette[foreground]
        masks[view] = foreground > 0
    volume = np.ones_like(labels, dtype=bool)
    for view, mask in masks.items():
        volume &= np.expand_dims(mask, _VIEWS[view][0])
    return volume, images, masks


@pytest.mark.parametrize("rotation", [0, 3])
def test_orthogonal_blocks_with_a_fully_occluded_projection(rotation):
    labels = np.zeros((37, 37, 27), np.uint8)
    labels[3:34, 4:33, 3:9] = 1
    labels[6:16, 7:17, 9:23] = 2
    labels[20:29, 7:17, 9:18] = 3
    labels[9:15, 21:28, 9:20] = 4
    volume, images, masks = _drawing(np.rot90(labels, rotation))
    fit = fit_solids(volume, images, masks)
    assert fit is not None
    cleaned, solids = fit
    assert len(solids) == 4
    assert np.array_equal(cleaned, np.rot90(labels > 0, rotation))
    views = [p["evidence"]["observedViews"] for p in solids]
    assert all(len(observed) >= 2 for observed in views)
    for name, mask in masks.items():
        assert sum(name in observed for observed in views) == len(np.unique(images[name][mask], axis=0))
    if rotation == 0:
        assert any(len(observed) == 2 for observed in views)


def test_uniform_geometry_with_painted_stripes_cannot_create_parts():
    labels = np.zeros((36, 36, 36), np.uint8)
    for i in range(3):
        labels[3:33, 3:33, 3 + i * 10 : 13 + i * 10] = i + 1
    assert fit_solids(*_drawing(labels)) is None


@pytest.mark.parametrize("rotation", [0, 1])
def test_visible_round_end_identifies_an_axis_across_a_continuous_member(rotation):
    labels = np.zeros((66, 66, 55), np.uint8)
    labels[15:48, 13:42, 3:12] = 1
    labels[24:40, 31:40, 12:37] = 2
    labels[4:62, 21:31, 25:37] = 3
    u, depth, v = np.ogrid[:66, :66, :55]
    labels[((u - 30) ** 2 + (v - 31) ** 2 <= 7**2) & (depth >= 9) & (depth <= 44)] = 4
    volume, images, masks = _drawing(np.rot90(labels, rotation))
    fit = fit_solids(volume, images, masks)
    assert fit
    whole, parts = fit
    assert len(parts) == 4
    shaft = next(p for p in parts if p["kind"] == "radial")
    member = next(p for p in parts if p["evidence"].get("crossingAxis"))
    assert shaft["axis"] == member["axis"] == 1 - rotation
    assert np.delete(member["joint"], shaft["axis"]) == pytest.approx(shaft["evidence"]["center"])
    assert (member["mask"] & shaft["mask"]).any()
    for axis in range(3):
        assert np.array_equal(whole.any(axis), volume.any(axis))
