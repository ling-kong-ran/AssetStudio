"""GLB diagnostic tests use independent synthetic scenes, never concept sheets."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core_daemon.delivery_audit import audit_delivery
from core_daemon.draft_views import _texture
from core_daemon.model_quality import evaluate_model
from core_daemon.multiview_glb import _GLB

_L = (25, 39, 122)
_R = (210, 70, 13)


def _quad(writer, x0, x1, z, color=None, texture=None):
    points = np.array([[x0, 1, z], [x0, -1, z], [x1, -1, z], [x1, 1, z], [50, 80, 90]])
    attrs = {"POSITION": writer.array(points, "VEC3", True)}
    prim = {"attributes": attrs, "indices": writer.array(np.array([0, 1, 2, 0, 2, 3]), "SCALAR")}
    if color is not None:
        prim["material"] = writer.material("Swatch", color=color, metallic=0.0, roughness=0.74)
    if texture is not None:
        buffer = BytesIO()
        Image.fromarray(texture).save(buffer, format="PNG")
        prim["material"] = writer.material("Print", texture=buffer.getvalue(), metallic=0.0, roughness=0.74)
        attrs["TEXCOORD_0"] = writer.array(np.array([[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]), "VEC2")
    writer.primitives.append(prim)


def _reference():
    mask = np.ones((240, 240), bool)
    rgb = np.empty((240, 240, 3), np.uint8)
    rgb[:, :120] = _L
    rgb[:, 120:] = _R
    return rgb, mask


def _make(path, writer, **kwargs):
    path.write_bytes(writer.pack({"scores": {"structure": 1, "texture": 5}}))
    return evaluate_model(path, audit_delivery(path), **kwargs)


def test_distinguish_printed_edge_from_depth_and_missing_texture(tmp_path):
    rgb, mask = _reference()
    path = tmp_path / "test.glb"
    masks = {"front": (rgb, mask)}
    writer = _GLB()
    _quad(writer, -1, 0, 0.24, _L)
    _quad(writer, 0, 1, 0, _R)
    stepped = _make(path, writer, masks=masks, budget=2, output_dir=tmp_path / "passes")
    writer = _GLB()
    _quad(writer, -1, 1, 0, texture=rgb)
    printed = _make(path, writer, masks=masks)
    writer = _GLB()
    _quad(writer, -1, 1, 0, _L)
    flat = _make(path, writer, masks=masks)
    for q in (stepped, printed, flat):
        assert not q["warnings"]
        assert q["scores"]["structure"] > 99
        assert all(0 <= v <= 100 for v in q["scores"].values())
        json.dumps(q, allow_nan=False)
    assert stepped["scores"]["detail"] > 95
    assert printed["scores"]["detail"] == flat["scores"]["detail"] == 0
    assert printed["scores"]["surface"] > 95 > flat["scores"]["surface"]
    assert printed["scores"]["texture"] > 90 > flat["scores"]["texture"]
    assert stepped["scores"]["engine"] == 50
    assert stepped["scores"]["material"] == 100
    assert any(r["issue"] == "geometry_edge_missing" for r in printed["regions"])
    assert any(r["issue"] == "texture_blur" for r in flat["regions"])
    assert set(stepped["renders"]) == {"front", "right", "top"}
    files = stepped["renders"]["front"]
    assert set(files) == {"color", "clay", "error"}
    assert all(Path(p).is_file() for p in files.values())
    color = np.asarray(Image.open(files["color"]))
    clay = np.asarray(Image.open(files["clay"]))
    assert tuple(color[80, 100, :3]) == _L
    assert tuple(color[80, 210, :3]) == _R
    assert (clay[..., 0] == clay[..., 1]).all() and (clay[..., 0] == clay[..., 2]).all()
    assert np.array_equal(color[..., 3], clay[..., 3])


def test_bbox_tight_foreground_negative_space_and_no_held_out_input(tmp_path):
    writer = _GLB()
    _quad(writer, -1, 1, 0, _L)
    mask = np.zeros((600, 480), bool)
    mask[300:500, 40:240] = True
    mask[315:365, 180:230] = False
    path = tmp_path / "square.glb"
    first = _make(path, writer, masks={"front": mask, "iso": mask})
    second = evaluate_model(
        path,
        {**audit_delivery(path), "heldOut": {"silhouetteIoU": 0}},
        masks={"front": mask[300:500, 40:240], "iso": ~mask},
    )
    assert first == second
    assert list(first["views"]) == ["front"]
    assert 92 < first["scores"]["structure"] < 95
    assert all(first["scores"][k] is None for k in ("detail", "surface", "texture"))
    worst = first["regions"][0]
    assert worst["issue"] == "silhouette_excess" and worst["view"] == "front"
    x, y, X, Y = worst["bbox01"]
    assert 0.65 < x < X <= 1 and 0 <= y < Y < 0.4
    assert 0 < worst["severity"] <= 1


def test_material_boundaries_do_not_lower_texture_score_but_uv_jumps_still_do(tmp_path):
    writer = _GLB()
    rgb, mask = _reference()
    masks = {"front": (rgb, mask)}
    _quad(writer, -1, 0, 0, texture=rgb)
    _quad(writer, 0, 1, 0, texture=rgb)
    for i, prim in enumerate(writer.primitives):
        uv = np.array([[.1, 0], [.1, 1], [.4, 1], [.4, 0], [.1, 0]])
        uv[:, 0] += i * .5
        prim["attributes"]["TEXCOORD_0"] = writer.array(uv, "VEC2")
    path = tmp_path / "paint.glb"
    painted = _make(path, writer, masks=masks)
    info = painted["evidence"]["texture"]
    assert info["sampledSplitEdges"] == 1 and info["meanSplitColorJumpPct"] == 100
    assert info["scoredSplitEdges"] == 0 and info["scoredSplitColorJumpPct"] is None
    assert painted["scores"]["texture"] > 90

    # Same image, vertex positions and UVs, but two charts of one material.
    writer.primitives[1]["material"] = writer.primitives[0]["material"]
    split = _make(path, writer, masks=masks)
    info = split["evidence"]["texture"]
    assert info["scoredSplitEdges"] == 1 and info["scoredSplitColorJumpPct"] == 100
    assert split["scores"]["texture"] < painted["scores"]["texture"]
    legacy = audit_delivery(path)
    seams = legacy["nodes"][0]["surfaceSeams"]
    del seams["sameMaterialBaseColorStep8bit"], seams["crossMaterialBaseColorStep8bit"]
    assert evaluate_model(path, legacy, masks=masks)["scores"] == split["scores"]


def test_opaque_depth_order_and_invalid_evidence(tmp_path):
    writer = _GLB()
    _quad(writer, -1, 1, 1, _R)
    _quad(writer, -1, 1, -1, _L)
    rgb, mask = _reference()
    rgb[:] = _R
    path = tmp_path / "panels.glb"
    with pytest.raises(ValueError):
        _make(path, writer, masks={"front": (rgb, mask), "rear": (rgb, mask)})
    result = _make(path, writer, masks={"front": (rgb, mask), "back": (rgb, mask)})
    assert result["views"]["front"]["baseColorMatch"] > 99
    assert result["views"]["back"]["baseColorMatch"] < 20
    assert result["scores"]["detail"] is result["scores"]["texture"] is None
    assert {item["view"] for item in result["regions"]} == {"back"}
    no_ref = evaluate_model(path, audit_delivery(path))
    assert not no_ref["views"] and not no_ref["regions"]
    assert no_ref["scores"]["structure"] is None
    broken = evaluate_model(tmp_path / "missing.glb", {})
    assert broken["warnings"] and all(v is None for v in broken["scores"].values())


def test_top_orientation_and_unsupported_views(tmp_path):
    writer = _GLB()
    points = writer.array(np.array([[0, 0, 0], [0, 0, -2], [1, 0, -2]]), "VEC3", True)
    writer.primitives.append({"attributes": {"POSITION": points}})
    expected = np.tri(200, 200, dtype=bool).T[::2]
    path = tmp_path / "plate.glb"
    good = _make(path, writer, masks={"top": expected})
    flipped = evaluate_model(path, audit_delivery(path), masks={"top": expected}, flip_top=(True, False))
    rotated = evaluate_model(
        path, audit_delivery(path), masks={"top": np.rot90(expected)}, top_orientation="x_horiz"
    )
    assert good["scores"]["structure"] > 98
    assert rotated["scores"]["structure"] > 98
    assert flipped["scores"]["structure"] < 40
    assert good["scores"]["material"] == 0
    assert not good["renders"]


def test_unrelated_depth_noise_penalized_even_when_reference_line_is_present(tmp_path):
    writer = _GLB()
    masks = {"front": _reference()}
    for i in range(12):
        _quad(writer, i / 6 - 1, (i + 1) / 6 - 1, (i % 2) * 0.3, _L if i < 6 else _R)
    report = _make(tmp_path / "stripes.glb", writer, masks=masks)
    assert report["views"]["front"]["clayEdgeSupport"] > 98
    assert report["scores"]["detail"] < 40
    assert report["scores"]["surface"] > 98


def test_cutout_and_color_seam_identify_different_locations(tmp_path):
    writer = _GLB()
    rgb, mask = _reference()
    rgba = np.dstack([rgb, np.full_like(mask, 255, dtype=np.uint8)])
    rgba[120:200, 30:90, 3] = 0
    _quad(writer, -1, 1, 0, texture=rgba)
    writer.materials[0]["alphaMode"] = "MASK"
    rgb[:] = _L
    path = tmp_path / "cutout.glb"
    report = _make(path, writer, masks={"front": (rgb, mask)})
    missing = next(p for p in report["regions"] if p["issue"] == "silhouette_missing")
    seam = next(p for p in report["regions"] if p["issue"] == "texture_seam")
    assert missing["bbox01"][2] < 0.4 and missing["bbox01"][1] > 0.4
    assert seam["bbox01"][0] < 0.5 < seam["bbox01"][2]
    assert 90 < report["scores"]["structure"] < 94
    assert report["scores"]["texture"] is None  # no reference transitions to compare
    # An opaque material shows the same pixels, whatever the picture's alpha channel holds.
    writer.materials[0]["alphaMode"] = "OPAQUE"
    assert _make(path, writer, masks={"front": (rgb, mask)})["scores"]["structure"] > 99


def test_a_picture_outside_the_file_is_refused():
    doc = SimpleNamespace(gltf={"images": [{"uri": "https://example.invalid/texture.png"}]})
    with pytest.raises(ValueError, match="embedded"):
        _texture(doc, 0)


@pytest.mark.parametrize("binding", [
    pytest.param({"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1}}}, id="uv set is missing"),
    pytest.param({"index": 0, "texCoord": "invalid"}, id="uv set is not a number"),
    pytest.param({"index": 99}, id="texture is missing"),
])
def test_invalid_optional_map_does_not_disable_geometry_or_duplicate_slot_count(tmp_path, binding):
    writer = _GLB()
    rgb, mask = _reference()
    _quad(writer, -1, 0, 0.1, texture=rgb)
    _quad(writer, 0, 1, 0, texture=rgb)
    writer.primitives[1]["material"] = 0
    writer.materials[0]["normalTexture"] = binding
    report = _make(tmp_path / "missing-channel.glb", writer, masks={"front": mask})
    assert report["evidence"]["material"]["shadingMapSlots"] == 1
    assert report["evidence"]["material"]["invalidMaps"] == 1
    assert report["scores"]["material"] == 0
    assert report["scores"]["structure"] > 99
